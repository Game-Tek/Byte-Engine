//! Proxy surface bakes: how the bake of a cell's proxy hands its surface to the renderer's GPU baker, and stores what
//! comes back.
//!
//! The [levels reference](/docs/reference/assets/levels#baked-surfaces) specifies the textures and the material a
//! bake stores.

use crate::{
	Link, ProcessedAsset, ResourceId, ResourceManager,
	asset::handler::{BakeContext, LoadErrors, implementations::shaders::bema::assemble_shader},
	processing::processors::{
		Semantic,
		mesh::{Placement, ProxySurfaceGeometry},
	},
	resources::{
		geometry::mesh::MeshModel,
		image::Image,
		shading::material::{
			AssembledShader, Material, MaterialModel, Shader, ValueModel, Variant, VariantModel, VariantVariableModel,
		},
	},
	types::{AlphaMode, Gamma},
};

/// The name of the setting that holds the identity of the installed [`ProxySurfaceBaker`].
pub(crate) const PROXY_SURFACE_BAKER_SETTING: &str = "proxy_surface_baker";

/// The coverage below which the material of a proxy with clear texels lets a pixel through.
const COVERAGE_CUTOFF: f32 = 0.5;
/// How many meshes, variants, or images a surface bake asks for at once.
const CONCURRENCY: usize = 8;

const DOCS_PATH: &str = "reference/assets/levels#baked-surfaces";

/// The `ProxySurfaceBaker` trait lets the renderer draw the textures of a cell's proxy for the asset manager, which
/// knows nothing about GPUs.
///
/// Install one with
/// [`AssetManager::set_proxy_surface_baker`](crate::asset::manager::AssetManager::set_proxy_surface_baker) in the
/// application's baking configuration, as `configure_default_baking` does.
pub trait ProxySurfaceBaker: Send + Sync {
	/// Returns a fingerprint of the baker's code and configuration. Changing it makes every proxy with a baked surface
	/// stale.
	fn identity(&self) -> u64;

	/// Returns the ID of the ray generation shader the bake runs, which bakes before it starts.
	fn ray_generation(&self) -> &'static str;

	/// Returns the ID of the assembled shader that reads the surface a ray stops at, a `.uber` resource.
	///
	/// A proxy's bake assembles it from the materials of the proxy's sources only, and passes it in
	/// [`ProxySurfaceRequest::hit_shader`].
	fn hit_shader(&self) -> &'static str;

	/// Returns the ID of the material that every baked surface's variant is a variant of. Its variables `albedo`,
	/// `normal`, and `surface` take the textures of [`ProxyLayer::ALL`].
	fn material(&self) -> &'static str;

	/// Returns the work that draws the surface `request` describes. It runs on a thread of its own and reads the
	/// sources, their materials, and the shaders through the resource manager it receives. On failure it returns the
	/// most likely cause, worded to follow "The most likely cause is".
	fn bake(&self, request: ProxySurfaceRequest) -> Box<dyn FnOnce(ResourceManager) -> Result<ProxySurface, String> + Send>;
}

/// The `ProxySurfaceRequest` struct tells a [`ProxySurfaceBaker`] which proxy to draw textures for and what the
/// textures record.
pub struct ProxySurfaceRequest {
	/// The proxy's vertices: positions, unit normals, and texture coordinates in the unit square.
	pub positions: Vec<[f32; 3]>,
	pub normals: Vec<[f32; 3]>,
	pub uvs: Vec<[f32; 2]>,
	/// Three vertices for each of the proxy's triangles.
	pub indices: Vec<u32>,
	/// The meshes whose surfaces the textures record, in the proxy's space.
	pub sources: Vec<ProxySource>,
	pub sampling: ProxySampling,
	/// The shader [`ProxySurfaceBaker::hit_shader`] names, assembled from the materials of `sources`.
	pub hit_shader: AssembledShader,
}

/// The `ProxySource` struct is one mesh a proxy stands for, with every place its cell puts it.
pub struct ProxySource {
	/// The ID of the stored mesh.
	pub mesh: String,
	pub placements: Vec<Placement>,
}

/// The `ProxySampling` struct is how finely a surface bake reads the sources, as the Side, Width, and Rays rows of
/// the reference define them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProxySampling {
	/// The texels along each side of the square textures.
	pub side: u32,
	/// How far apart neighboring texels lie on the proxy, in meters.
	pub width: f32,
	/// How far above a texel's point its rays start, in meters. They run twice as far.
	pub reach: f32,
}

/// The `ProxyLayer` enum names the textures of a baked surface, so the bake and the baker agree on their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyLayer {
	/// The base color, sRGB-encoded, with the coverage in alpha.
	Albedo,
	/// The shading normal in the proxy's space, each axis mapped from -1 through 1 to 0 through 1.
	Normal,
	/// The occlusion, the roughness, and the metalness, in that order.
	Surface,
}

impl ProxyLayer {
	pub const ALL: [Self; 3] = [Self::Albedo, Self::Normal, Self::Surface];

	/// Returns the name of the layer's resource after the proxy's ID, and of the material variable that takes it.
	pub const fn name(self) -> &'static str {
		match self {
			Self::Albedo => "albedo",
			Self::Normal => "normal",
			Self::Surface => "surface",
		}
	}
}

/// The `ProxySurface` struct holds the textures a [`ProxySurfaceBaker`] drew, before they are encoded and stored.
pub struct ProxySurface {
	/// Each layer in [`ProxyLayer::ALL`] order: `side × side` RGBA texels of 8 bits, rows from the top. The albedo's
	/// color channels are sRGB-encoded; every other channel is linear.
	pub layers: [Vec<u8>; 3],
}

/// Returns the ID of the texture `layer` of the proxy `proxy`.
pub fn proxy_layer_id(proxy: &str, layer: ProxyLayer) -> String {
	format!("{proxy}/{}", layer.name())
}

/// Returns the ID of the material variant the proxy `proxy` draws its baked surface with.
pub fn proxy_material_id(proxy: &str) -> String {
	format!("{proxy}/material")
}

/// Draws and stores the textures of the proxy `proxy`, whose unwrapped triangles are `geometry`, and returns the
/// variant the proxy's mesh draws with.
///
/// Next, store the proxy's mesh with that variant as its only material.
pub(crate) async fn bake_surface(
	context: BakeContext<'_>,
	proxy: ResourceId<'_>,
	geometry: ProxySurfaceGeometry<'_>,
	sources: Vec<ProxySource>,
	sampling: ProxySampling,
) -> Result<Link<VariantModel>, LoadErrors> {
	let fail = |cause: &str, fix: &str| {
		context.error(format_args!(
			"Proxy '{}' can't bake its surface. The most likely cause is {cause}. {fix}; see {}.",
			proxy.as_ref(),
			crate::online_docs_url(DOCS_PATH)
		));
		LoadErrors::FailedToProcess
	};
	let Some(baker) = context.proxy_surface_baker() else {
		return Err(fail(
			"an asset manager without a proxy surface baker",
			"Install one with `AssetManager::set_proxy_surface_baker`, as `configure_default_baking` does, or set `cells.proxy.surface = \"source\"` in the level's settings",
		));
	};

	// The baker traces the sources as the renderer loads them, so their materials, the materials' images, and the
	// bake's shaders are stored before it starts.
	let ids: Vec<String> = sources.iter().map(|source| source.mesh.clone()).collect();
	let meshes = context.bake_dependencies::<MeshModel>(&ids, CONCURRENCY).await?;
	let mut materials = Vec::<Link<VariantModel>>::new();
	for mesh in &meshes {
		for material in &context.model(mesh).await?.materials {
			if !materials.iter().any(|known| known.id() == material.id()) {
				materials.push(material.clone());
			}
		}
	}
	let material_ids: Vec<String> = materials.iter().map(|material| material.id().to_string()).collect();
	context
		.bake_dependencies::<VariantModel>(&material_ids, CONCURRENCY)
		.await?;
	super::bake_material_images(context, material_ids.iter().map(String::as_str)).await?;
	let generators = context.assembling_generators(baker.hit_shader())?;
	let shader_prefix = format!("{}/shaders/", proxy.as_ref());
	let hit_shader = assemble_shader(
		context,
		baker.hit_shader(),
		&generators,
		&material_ids,
		&materials,
		&shader_prefix,
	)
	.await?;
	context.bake_dependency::<Shader>(baker.ray_generation()).await?;
	let parent = context.bake_dependency::<MaterialModel>(baker.material()).await?;
	let domain = context.request::<Material>(baker.material()).await?.resource().domain.clone();

	let side = sampling.side;
	context.info(format_args!(
		"Baking the surface of '{}' into {side} × {side} texels from {} meshes.",
		proxy.as_ref(),
		sources.len()
	));
	let request = ProxySurfaceRequest {
		positions: geometry.positions.to_vec(),
		normals: geometry.normals.to_vec(),
		uvs: geometry.uvs.to_vec(),
		indices: geometry.indices.to_vec(),
		sources,
		sampling,
		hit_shader,
	};
	let surface = context
		.with_resource_thread("Proxy Surface Bake", baker.bake(request))
		.await?
		.map_err(|cause| {
			fail(
				&cause,
				"Bake the level on a machine whose GPU traces rays, or set `cells.proxy.surface = \"source\"` in the level's settings",
			)
		})?;
	let texels = (side * side) as usize * 4;
	if surface.layers.iter().any(|layer| layer.len() != texels) {
		return Err(fail(
			"a proxy surface baker that returned textures of another size than it was asked for",
			"Fix the baker",
		));
	}

	// A texel no ray reached is clear, so one below full coverage means the proxy must let pixels through.
	let masked = surface.layers[0].as_chunks::<4>().0.iter().any(|texel| texel[3] < u8::MAX);
	let ids = ProxyLayer::ALL.map(|layer| proxy_layer_id(proxy.as_ref(), layer));
	// The layers encode independently, so they mip-map and compress at the same time.
	let stored = utils::r#async::join_all(ProxyLayer::ALL.into_iter().zip(&ids).zip(surface.layers).map(
		|((layer, id), texels)| {
			let (semantic, gamma, coverage) = match layer {
				ProxyLayer::Albedo => (Semantic::Albedo, Gamma::SRGB, masked.then_some(COVERAGE_CUTOFF)),
				ProxyLayer::Normal | ProxyLayer::Surface => (Semantic::Other, Gamma::Linear, None),
			};
			super::store_rgba_image(context, id, semantic, gamma, coverage, side, texels)
		},
	))
	.await;
	stored.into_iter().collect::<Result<Vec<()>, _>>()?;

	let variables = ProxyLayer::ALL
		.into_iter()
		.zip(&ids)
		.map(|(layer, id)| VariantVariableModel {
			name: layer.name().to_string(),
			r#type: "Texture2D".to_string(),
			value: ValueModel::Image(context.link(id)),
			dynamic: false,
		})
		.collect();
	let variant = VariantModel {
		material: parent,
		domain,
		variables,
		alpha_mode: if masked {
			AlphaMode::Mask(COVERAGE_CUTOFF)
		} else {
			AlphaMode::Opaque
		},
		double_sided: false,
		displacement_bound: 0.0,
	};
	let variant_id = proxy_material_id(proxy.as_ref());
	Ok(context
		.store(ProcessedAsset::new(ResourceId::new(&variant_id), variant), &[])
		.await?
		.into())
}
