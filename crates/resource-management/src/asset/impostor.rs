//! Impostor bakes: how a model's mesh bake hands its impostor to the renderer's GPU baker, and stores what comes back.
//!
//! The [impostors reference](/docs/reference/rendering/impostors) specifies the resources a bake stores.

use crate::{
	ProcessedAsset, Link, ResourceId, ResourceManager,
	asset::handler::{BakeContext, LoadErrors, implementations::shaders::bema::assemble_shader},
	formats::bemx,
	processing::processors::{
		Semantic,
		impostor::{IMPOSTOR_FRAGMENT, ImpostorAtlas, ImpostorLayer, ImpostorSettings, impostor_layer_id, impostor_variant_id},
		mesh::MeshProcessorSession,
	},
	resources::{
		image::Image,
		shading::{
			material::{AssembledShader, Material, MaterialModel, ValueModel, Variant, VariantModel, VariantVariableModel},
			pipeline::Pipeline,
		},
	},
	types::{AlphaMode, Gamma},
};

/// The name of the setting that holds the identity of the installed [`ImpostorBaker`].
pub(crate) const IMPOSTOR_BAKER_SETTING: &str = "impostor_baker";

/// The domain an impostor's material must belong to.
pub const IMPOSTOR_DOMAIN: &str = "Impostor";

/// The geometric properties a graph of the [`IMPOSTOR_DOMAIN`] reads with `geompropvalue`, with their types. A program
/// that draws an impostor declares each it carries as a local of the same name.
pub const IMPOSTOR_PROPERTIES: [(&str, bemx::Type); 6] = [
	("impostor_base_color", bemx::Type::Vector3),
	("impostor_normal", bemx::Type::Vector3),
	("impostor_roughness", bemx::Type::Float),
	("impostor_metalness", bemx::Type::Float),
	("impostor_occlusion", bemx::Type::Float),
	("impostor_coverage", bemx::Type::Float),
];

const DOCS_PATH: &str = "reference/rendering/impostors";

/// The `ImpostorBaker` trait lets the renderer draw impostor atlases for the asset manager, which knows nothing about
/// GPUs.
///
/// Install one with [`AssetManager::set_impostor_baker`](crate::asset::manager::AssetManager::set_impostor_baker) in
/// the application's baking configuration, as `configure_default_baking` does.
pub trait ImpostorBaker: Send + Sync {
	/// Returns a fingerprint of the baker's code and configuration. Changing it makes every model with an impostor
	/// stale.
	fn identity(&self) -> u64;

	/// Returns the assembled surface capture shader ID the bake always runs.
	fn surface_shader(&self) -> &'static str;

	/// Returns the assembled masked-coverage shader ID the bake runs when a mesh has at least one masked material, if
	/// any.
	fn coverage_shader(&self) -> Option<&'static str>;

	/// Returns the IDs of the pipelines the bake runs, which bake before it starts.
	fn pipelines(&self) -> &[&'static str];

	/// Returns the work that draws the atlas `request` describes. It runs on a thread of its own and reads the mesh, its
	/// materials, and the shaders through the resource manager it receives. On failure it returns the most likely
	/// cause, worded to follow "The most likely cause is".
	fn bake(&self, request: ImpostorRequest) -> Box<dyn FnOnce(ResourceManager) -> Result<ImpostorAtlas, String> + Send>;
}

/// The `ImpostorRequest` struct tells an [`ImpostorBaker`] which mesh to draw and how.
pub struct ImpostorRequest {
	/// The ID of the stored mesh, which holds every primitive except its impostor.
	pub mesh: String,
	pub settings: ImpostorSettings,
	/// The bake sphere in mesh space, xyz center and w radius.
	pub sphere: [f32; 4],
	/// The assembled surface shader from [`ImpostorBaker::surface_shader`], built from this mesh's materials only.
	pub surface_shader: AssembledShader,
	/// The assembled masked-coverage shader from [`ImpostorBaker::coverage_shader`], present when the mesh uses at least
	/// one masked material.
	pub coverage_shader: Option<AssembledShader>,
}

/// Stores the mesh of a glTF or FBX model under `url`, with the impostor its BEAD file asks for, if any.
///
/// `materials` are the variants `mesh`'s material slots name. A model with an impostor stores its mesh twice: once
/// without the impostor, so the baker draws it, and once with it.
pub(crate) async fn commit_model_mesh(
	context: BakeContext<'_>,
	url: ResourceId<'_>,
	impostor: Option<ImpostorSettings>,
	mesh: MeshProcessorSession,
	materials: &[Link<VariantModel>],
) -> Result<(), LoadErrors> {
	let Some(settings) = impostor else {
		return super::commit_mesh(context, url, mesh, materials).await;
	};
	let invalid = |cause: &str, fix: &str| {
		context.error(format_args!(
			"Model '{}' can't bake its impostor. The most likely cause is {cause}. {fix}; see {}.",
			url.as_ref(),
			crate::online_docs_url(DOCS_PATH)
		));
		LoadErrors::FailedToProcess
	};
	if mesh.is_skinned() {
		return Err(invalid(
			"that the model is skinned, and impostors only stand in for rigid meshes",
			"Remove the `impostor` block from its BEAD file",
		));
	}
	if mesh.has_takeovers() {
		return Err(invalid(
			"authored detail levels whose primitives take over from others, as a billboard does",
			"Remove either the `impostor` block or the authored billboard level",
		));
	}
	let Some(baker) = context.impostor_baker() else {
		return Err(invalid(
			"an asset manager without an impostor baker",
			"Install one with `AssetManager::set_impostor_baker`, as `configure_default_baking` does",
		));
	};

	let mut full = mesh.clone();
	let sphere = full.push_impostor(materials.len(), settings.switch_size);

	// The baker draws the mesh as the renderer loads it, so the mesh, its materials' images, the bake's shaders, the
	// pipelines, and the impostor's parent material must be stored before it starts. Run independent steps concurrently.
	super::commit_mesh(context, url, mesh, materials).await?;
	let ids = materials.iter().map(|material| material.id().to_string()).collect::<Vec<_>>();

	let has_masked_material = utils::r#async::try_join_all(ids.iter().map(|id| context.request::<Variant>(id)))
		.await?
		.iter()
		.any(|variant| matches!(variant.resource().alpha_mode, AlphaMode::Mask(_)));

	let shader_prefix = format!("{}#{IMPOSTOR_FRAGMENT}/shaders/", url.get_base().as_ref());
	let surface_shader_id = baker.surface_shader();
	let surface_generators = context.assembling_generators(surface_shader_id)?;
	let coverage_shader_task = if has_masked_material {
		baker
			.coverage_shader()
			.map(|id| Ok::<_, LoadErrors>((id, context.assembling_generators(id)?)))
			.transpose()?
	} else {
		None
	};

	let (images_res, surface_shader_res, coverage_shader_res, pipelines_res, parent_res) = utils::r#async::join5(
		super::bake_material_images(context, ids.iter().map(String::as_str)),
		assemble_shader(context, surface_shader_id, &surface_generators, &ids, materials, &shader_prefix),
		async {
			match coverage_shader_task {
				Some((coverage_id, generators)) => {
					assemble_shader(context, coverage_id, &generators, &ids, materials, &shader_prefix)
						.await
						.map(Some)
				}
				None => Ok(None),
			}
		},
		utils::r#async::try_join_all(
			baker
				.pipelines()
				.iter()
				.map(|pipeline| context.bake_dependency::<Pipeline>(pipeline)),
		),
		context.bake_dependency::<MaterialModel>(&settings.material),
	)
	.await;
	images_res?;
	let surface_shader = surface_shader_res?;
	let coverage_shader = coverage_shader_res?;
	pipelines_res?;
	let parent = parent_res?;

	let domain = context.request::<Material>(&settings.material).await?.resource().domain.clone();
	if domain != IMPOSTOR_DOMAIN {
		return Err(invalid(
			&format!(
				"that its material '{}' belongs to the `{domain}` domain instead of `{IMPOSTOR_DOMAIN}`",
				settings.material
			),
			"Set `impostor.material` to an `Impostor` domain material, or leave it out for the engine's",
		));
	}

	let base = url.get_base();
	let request = ImpostorRequest {
		mesh: url.as_ref().to_string(),
		settings: settings.clone(),
		sphere,
		surface_shader,
		coverage_shader,
	};
	context.info(format_args!(
		"Baking the impostor of '{}' into {} × {} frames.",
		url.as_ref(),
		settings.frames,
		settings.frames
	));
	let atlas = context
		.with_resource_thread("Impostor Bake", baker.bake(request))
		.await?
		.map_err(|cause| {
			invalid(
				&cause,
				"Bake the model on a machine whose GPU supports mesh shading, or check its materials",
			)
		})?;

	let ids = ImpostorLayer::ALL.map(|layer| impostor_layer_id(base.as_ref(), layer));
	// The layers encode independently, so they mip-map and compress at the same time.
	utils::r#async::try_join_all(ImpostorLayer::ALL.into_iter().zip(&ids).zip(atlas.layers).map(
		|((layer, id), data)| store_layer(context, id, layer, atlas.resolution, data, settings.alpha_cutoff),
	))
	.await?;
	let mut variables = Vec::with_capacity(5);
	for (layer, id) in ImpostorLayer::ALL.into_iter().zip(&ids) {
		variables.push(VariantVariableModel {
			name: layer.name().to_string(),
			r#type: "Texture2D".to_string(),
			value: ValueModel::Image(context.link(id)),
			dynamic: false,
		});
	}
	for (name, value) in [
		("frames", settings.frames as f32),
		("projection", settings.projection.material_value()),
	] {
		variables.push(VariantVariableModel {
			name: name.to_string(),
			r#type: "float".to_string(),
			value: ValueModel::Scalar(value),
			dynamic: false,
		});
	}
	let variant = VariantModel {
		material: parent,
		domain,
		variables,
		alpha_mode: AlphaMode::Mask(settings.alpha_cutoff),
		double_sided: false,
		displacement_bound: 0.0,
	};
	let variant_id = impostor_variant_id(base.as_ref());
	let variant: Link<VariantModel> = context
		.store(ProcessedAsset::new(ResourceId::new(&variant_id), variant), &[])
		.await?
		.into();

	let mut materials = materials.to_vec();
	materials.push(variant);
	super::commit_mesh(context, url, full, &materials).await
}

/// Encodes one atlas layer through the image processor and stores it under `id`.
async fn store_layer(
	context: BakeContext<'_>,
	id: &str,
	layer: ImpostorLayer,
	resolution: u32,
	texels: Vec<u8>,
	alpha_cutoff: f32,
) -> Result<(), LoadErrors> {
	let (semantic, gamma, coverage) = match layer {
		// Albedo's alpha is coverage, which its smaller levels keep at the cutoff, as a masked material's do.
		ImpostorLayer::Albedo => (Semantic::Albedo, Gamma::SRGB, Some(alpha_cutoff)),
		ImpostorLayer::NormalDepth | ImpostorLayer::Surface => (Semantic::Other, Gamma::Linear, None),
	};
	super::store_rgba_image(context, id, semantic, gamma, coverage, resolution, texels).await
}
