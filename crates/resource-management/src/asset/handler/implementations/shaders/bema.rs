/// Reads the files of every module set `generator` names through `context`, which records each file, and each file a
/// module could live in but doesn't, as a source of the bake.
async fn load_program_modules(context: &BakeContext<'_>, generator: &dyn ProgramGenerator) -> Result<ProgramModules, String> {
	let mut modules = ProgramModules::default();
	for set in generator.module_sets() {
		// The sets name modules from the asset root, so the ID they would be relative to is never used.
		let files = super::besl::read_module_files(context, ResourceId::new(""), &uses(set)).await?;
		modules.add(set, files);
	}
	Ok(modules)
}

/// The `VariantProgram` struct owns what a bake reads of one material variant to build its arm, so the
/// [`AssembledMaterial`] passed to a [`ProgramGenerator`] can borrow it. Read one with [`VariantProgram::read`].
struct VariantProgram {
	graph: bemx::Graph,
	parameters: Vec<MaterialParameter>,
	identity: u64,
	static_values: Vec<Vec<f32>>,
	alpha_mode: AlphaMode,
	domain: String,
}

impl VariantProgram {
	/// Reads the baked variant `variant`, whose ID is `id`, and its material, or returns `None` when `wanted` refuses
	/// the material's domain. Both become inputs of the bake, so a change to the program builds the arm again.
	async fn read(
		context: &BakeContext<'_>,
		id: &str,
		variant: &Link<VariantModel>,
		wanted: impl Fn(&str) -> bool,
		fail: &impl Fn(String) -> LoadErrors,
	) -> Result<Option<Self>, LoadErrors> {
		let read_error = |_| {
			fail(format!(
				"Failed to read variant '{id}' or its material. The most likely cause is a resource baked by another engine version. Bake again with `beld bake --force`."
			))
		};
		let variant = context.model(variant).await.map_err(read_error)?;
		let material = context.model(&variant.material).await.map_err(read_error)?;
		if !wanted(&material.domain) {
			return Ok(None);
		}
		Ok(Some(Self {
			graph: material.program.graph().map_err(fail)?,
			parameters: material.program.parameters(),
			identity: material.program.identity,
			static_values: variant.static_values().map(<[f32]>::to_vec).collect(),
			alpha_mode: variant.alpha_mode,
			domain: material.domain,
		}))
	}

	fn material(&self) -> AssembledMaterial<'_> {
		AssembledMaterial {
			graph: &self.graph,
			parameters: &self.parameters,
			identity: self.identity,
			static_values: &self.static_values,
			alpha_mode: self.alpha_mode,
			domain: &self.domain,
		}
	}
}

/// Returns the index of the first of `materials` for each key `key` gives, in key order, so the same materials
/// always build the same arms. A material `key` gives no key for has no arm.
///
/// Two materials share a key when they share a program and static values; any other pair that does is a hash
/// collision, which fails with the text to report.
fn arms_by_key(
	materials: &[AssembledMaterial<'_>],
	key: impl Fn(&AssembledMaterial<'_>) -> Result<Option<u32>, String>,
) -> Result<std::collections::BTreeMap<u32, usize>, String> {
	let mut by_key = std::collections::BTreeMap::<u32, usize>::new();
	for (index, material) in materials.iter().enumerate() {
		let Some(key) = key(material)? else {
			continue;
		};
		let arm = &materials[*by_key.entry(key).or_insert(index)];
		if arm.identity != material.identity || arm.static_values != material.static_values {
			return Err(format!(
				"Two different materials hash to arm key {key}. The most likely cause is a rare collision of the 32-bit key. Change one of the two materials' static values or graphs slightly, then bake again."
			));
		}
	}
	Ok(by_key)
}

/// The `EmbeddedPrograms` struct owns the variants a generator's per-material programs embed. Build one with
/// [`embedded_programs`], then pass [`Self::arms`] of [`Self::materials`] to [`ProgramGenerator::generate`].
#[derive(Default)]
struct EmbeddedPrograms {
	/// The variants with an arm, in key order, each with its key's decimal literal.
	programs: Vec<(String, VariantProgram)>,
}

impl EmbeddedPrograms {
	fn materials(&self) -> Vec<AssembledMaterial<'_>> {
		self.programs.iter().map(|(_, program)| program.material()).collect()
	}

	/// Returns one arm per program, which borrows `materials`, the result of [`Self::materials`].
	fn arms<'a>(&'a self, materials: &'a [AssembledMaterial<'a>]) -> Vec<AssembledArm<'a>> {
		let arms = self.programs.iter().zip(materials);
		arms.map(|((key, _), material)| AssembledArm { key, material }).collect()
	}
}

/// Returns the domain of the root material the `.bema` source `id` is a variant of, or `None` when `id` is a root
/// material, can't be read, or its chain of parents is longer than a variant of a variant.
///
/// The read isn't recorded as an input of the bake: it only decides which variants [`embedded_programs`] bakes, and
/// each of those becomes an input when it's baked.
async fn variant_source_domain(context: &BakeContext<'_>, id: &str) -> Option<String> {
	let read = async |id: &str| {
		let bytes = context
			.asset_storage_backend
			.inner
			.resolve(ResourceId::new(id), context.allocator)
			.await
			.ok()?;
		asset::parse_json(std::str::from_utf8(&bytes).ok()?).ok()
	};
	let mut parent = read(id).await?["parent"].as_str()?.to_string();
	// A variant's parent is a material, or another variant whose parent is one.
	for _ in 0..2 {
		let asset = read(&parent).await?;
		match asset["parent"].as_str() {
			Some(next) => parent = next.to_string(),
			None => return asset["domain"].as_str().map(str::to_string),
		}
	}
	None
}

/// Finds, bakes, and reads every variant of the domains `generator` embeds in its per-material programs, such as the
/// decal materials a surface shader blends.
///
/// It polls the `.bema` sources for variants of those domains and bakes each as a dependency, so a variant no bake
/// has reached yet is embedded too. It then adds the store's variants of each domain, such as ones another handler
/// generated. Both the listing and the query are inputs: a variant added, removed, or moved to another domain makes
/// the material that embeds them stale. A generator that embeds nothing reads nothing.
async fn embedded_programs(
	context: &BakeContext<'_>,
	generator: &dyn ProgramGenerator,
	fail: &impl Fn(String) -> LoadErrors,
) -> Result<EmbeddedPrograms, LoadErrors> {
	let domains = generator.embedded_domains();
	if domains.is_empty() {
		return Ok(EmbeddedPrograms::default());
	}

	let mut polled = Vec::new();
	for source in context.source_ids("*.bema").await? {
		if variant_source_domain(context, &source)
			.await
			.is_some_and(|domain| domains.contains(&domain.as_str()))
		{
			polled.push(source);
		}
	}
	context.bake_dependencies::<VariantModel>(&polled, 8).await?;

	// The polled variants count whatever the query returns: a store that was empty when it opened answers no query.
	let mut ids = polled;
	for domain in domains {
		ids.extend(context.query_resources(Query::new("Variant").eq("domain", *domain)).await?);
	}
	ids.sort_unstable();
	ids.dedup();
	let variants = context.bake_dependencies::<VariantModel>(&ids, 8).await?;

	let mut programs = Vec::with_capacity(variants.len());
	for (id, variant) in ids.iter().zip(&variants) {
		programs.extend(VariantProgram::read(context, id, variant, |_| true, fail).await?);
	}
	let materials = programs.iter().map(VariantProgram::material).collect::<Vec<_>>();
	let by_key = arms_by_key(&materials, |material| generator.embedded_key(material)).map_err(fail)?;
	drop(materials);
	// Keep only the program of each arm, beside its key.
	let mut programs = programs.into_iter().map(Some).collect::<Vec<_>>();
	Ok(EmbeddedPrograms {
		programs: by_key
			.into_iter()
			.filter_map(|(key, index)| Some((key.to_string(), programs[index].take()?)))
			.collect(),
	})
}

/// The ID of the [`SpecializedShaders`] that lists the shaders a DX12 bake compiled specialization variants for. The
/// variants of each one are the [`ShaderVariants`] at [`shader_variants_id`].
///
/// DX12 has no specialization constants, so a bake for it assembles this resource from every material variant the
/// store holds, after all of them; see [`shader_variants_resources`]. Other platforms specialize shaders when they
/// create pipelines and never bake it.
pub const SHADER_VARIANTS: &str = "byte_engine/shader-variants.variants";

/// Returns the resources a bake assembles to specialize shaders ahead of time: [`SHADER_VARIANTS`] where shaders
/// compile to DXIL, and none on any other platform.
///
/// A renderer that specializes its shaders adds them to the resources it names with
/// [`AssetManager::set_assembled_resources`].
pub fn shader_variants_resources() -> &'static [&'static str] {
	if PlatformShaderLanguage::current_platform().is_hlsl() {
		&[SHADER_VARIANTS]
	} else {
		&[]
	}
}

/// Returns the ID of the [`ShaderVariants`] of the shader whose ID is `shader`.
pub fn shader_variants_id(shader: &str) -> String {
	format!("{SHADER_VARIANTS}#{shader}")
}

/// The `GatheredShader` struct is one material shader that variants specialize, as [`gather_specializations`] finds
/// it: what the variant bake needs to generate the shader again and compile it once per set.
#[derive(Debug)]
struct GatheredShader {
	stage: ShaderTypes,
	/// The index of the first variant whose material has the shader.
	variant: usize,
	/// The distinct sets of constants, each sorted by constant ID.
	sets: BTreeSet<Vec<SpecializationConstant>>,
}

/// Groups the sets of specialization constants that material variants give their materials' shaders by the ID of the
/// shader, leaving out empty sets, which run the shader as it was baked.
///
/// Each item of `variants` is one variant: its material's shaders as `(stage, ID)` pairs, and the constants
/// [`ProgramGenerator::specializations`] gives each stage. Constants for a stage the material has no shader for are
/// skipped. Each set is sorted by constant ID, so variants that give a shader equal values share one set.
fn gather_specializations<'a>(
	variants: impl IntoIterator<Item = (Vec<(ShaderTypes, &'a str)>, Vec<(ShaderTypes, Vec<SpecializationConstant>)>)>,
) -> BTreeMap<&'a str, GatheredShader> {
	let mut gathered = BTreeMap::<&str, GatheredShader>::new();
	for (variant, (shaders, specializations)) in variants.into_iter().enumerate() {
		for (stage, mut constants) in specializations {
			let Some(&(_, shader)) = shaders.iter().find(|(shader_stage, _)| *shader_stage == stage) else {
				continue;
			};
			if constants.is_empty() {
				continue;
			}
			constants.sort_unstable();
			gathered
				.entry(shader)
				.or_insert_with(|| GatheredShader {
					stage,
					variant,
					sets: BTreeSet::new(),
				})
				.sets
				.insert(constants);
		}
	}
	gathered
}

impl MaterialProgram {
	/// Keeps `graph` and `parameters` so a renderer can generate the material's surface code after the bake.
	pub(crate) fn new(graph: &bemx::Graph, parameters: &[MaterialParameter]) -> Result<Self, String> {
		let reads_backdrop = graph.reads_backdrop();
		let translucent = graph.is_translucent();
		let displaces = graph.displaces();
		let fields = graph.fields().map(str::to_string).collect();
		let graph = serde_json::to_string(graph).map_err(|error| {
			format!("Failed to store the material graph: {error}. The most likely cause is a non-finite constant in it.")
		})?;
		let parameters = parameters
			.iter()
			.map(|parameter| ProgramParameter {
				name: parameter.name.clone(),
				data_type: parameter.kind.data_type().to_string(),
				dynamic: matches!(parameter.kind, ParameterKind::Dynamic(_)),
			})
			.collect::<Vec<_>>();
		let mut identity = graph.clone().into_bytes();
		for parameter in &parameters {
			identity.extend_from_slice(parameter.name.as_bytes());
			identity.push(0);
			identity.extend_from_slice(parameter.data_type.as_bytes());
			identity.push(u8::from(parameter.dynamic));
		}
		Ok(Self {
			identity: crate::resource::compression::payload_hash(&identity),
			graph,
			parameters,
			reads_backdrop,
			translucent,
			displaces,
			fields,
		})
	}

	/// Reads the graph back, checking it as [`bemx::GraphBuilder`] checks a new one.
	pub fn graph(&self) -> Result<bemx::Graph, String> {
		serde_json::from_str(&self.graph).map_err(|error| {
			format!(
				"Failed to read a stored material graph: {error}. The most likely cause is a material baked by another engine version. Bake it again with `beld bake --force`."
			)
		})
	}

	/// Returns the parameters the program binds, in the order the renderer binds them.
	pub fn parameters(&self) -> Vec<MaterialParameter> {
		self.parameters
			.iter()
			.map(|parameter| MaterialParameter {
				name: parameter.name.clone(),
				kind: ParameterKind::from_data_type(&parameter.data_type, parameter.dynamic)
					.expect("A stored program parameter was written from a valid kind."),
			})
			.collect()
	}
}

/// The `BEMAAssetHandler` struct bakes `.bema` materials, their variants, and the assembled evaluation shaders a
/// renderer names.
///
/// Each material targets the asset manager's [`ProgramGenerator`] of the domain it names.
pub struct BEMAAssetHandler;

impl BEMAAssetHandler {
	/// Bakes a material definition and the shader its graph generates.
	async fn bake_material<'a>(
		&self,
		context: BakeContext<'a>,
		url: ResourceId<'a>,
		asset: &Value,
	) -> Result<(), LoadErrors> {
		let invalid = |problem: &str| report_invalid(context, "material", url, problem);

		// The domain picks the renderer, and so the generator, that turns the graph into a shader.
		let domain = asset["domain"].as_str().ok_or_else(|| {
			invalid("it has no `domain`. The most likely cause is a material written without one. Set `domain` to the renderer that draws it, such as `\"World\"` or `\"UI\"`.")
		})?;
		let generator = context.program_generator(domain)?;
		let graph = asset["graph"].as_str().ok_or_else(|| {
			invalid("it names no `graph`. The most likely cause is a material written for the removed `shaders` field; point `graph` at a `.bemx` file instead.")
		})?;
		// A root material starts from an opaque, one-sided surface.
		let (alpha_mode, double_sided) =
			surface_coverage(asset, AlphaMode::Opaque, false).map_err(|problem| invalid(&problem))?;
		let asset_variables = asset["variables"].as_array().ok_or_else(|| {
			invalid("it has no `variables` array. The most likely cause is a missing or misspelt `variables` field.")
		})?;
		// Each variable is read once: the shader binds its parameter and the material stores its value.
		let (parameters, sources): (Vec<_>, Vec<_>) = asset_variables
			.iter()
			.map(material_variable)
			.collect::<Result<Vec<_>, _>>()
			.map_err(|problem| invalid(&problem))?
			.into_iter()
			.unzip();

		// Texture parameters can trigger independent dependency bakes; scalar values complete immediately.
		let invalid = &invalid;
		let value_requests = sources
			.iter()
			.map(|&(data_type, value)| async move { resolve_value(context, data_type, value, invalid).await });

		// The shader and the parameter values do not depend on each other, so they bake together. The shader compile
		// is boxed: its future holds tens of kilobytes, which would otherwise sit on the stack of every material bake.
		let (program, values) = std::future::join!(
			Box::pin(self.compile_graph(context, url, generator, ResourceId::new(graph), &parameters)),
			buffered_in_order(value_requests, 8),
		)
		.await;

		let parameters = parameters
			.into_iter()
			.zip(sources)
			.zip(values?)
			.map(|((parameter, (data_type, _)), value)| ParameterModel {
				dynamic: matches!(parameter.kind, ParameterKind::Dynamic(_)),
				name: parameter.name,
				r#type: data_type.to_string(),
				value,
			})
			.collect();
		let (shaders, program) = program?;
		backdrop_needs_blending(program.reads_backdrop, alpha_mode).map_err(|problem| invalid(&problem))?;
		let displacement_bound =
			displacement_bound(asset, program.displaces, None).map_err(|problem| invalid(&problem))?;

		let resource = MaterialModel {
			double_sided,
			alpha_mode,
			displacement_bound,
			domain: domain.to_string(),
			shaders,
			parameters,
			program,
		};

		context.store(ProcessedAsset::new(url, resource), &[]).await.map(drop)
	}

	/// Bakes one material variant by resolving its inherited parameters.
	async fn bake_variant<'a>(
		context: BakeContext<'a>,
		url: ResourceId<'a>,
		asset: &Value,
	) -> Result<(), LoadErrors> {
		let parent_material_url = asset["parent"].as_str().ok_or(LoadErrors::FailedToProcess)?;
		let material = context.bake_dependency(parent_material_url).await?;
		let authored_variables = asset["variables"].as_array().ok_or(LoadErrors::FailedToProcess)?;
		let invalid = |problem: &str| report_invalid(context, "material variant", url, problem);
		let value_of = |name: &str| {
			authored_variables
				.iter()
				.find(|variable| variable["name"].as_str() == Some(name))
				.map(|variable| &variable["value"])
				.filter(|value| !value.is_null())
		};
		let resource = variant_model(context, material, &value_of, asset, VariantSource::File, &invalid).await?;

		context.store(ProcessedAsset::new(url, resource), &[]).await.map(drop)
	}

	/// Bakes the assembled evaluation shader `url`, a `.uber` resource with no asset behind it, from every material
	/// variant the store holds.
	///
	/// The generator decides from `url` and each material which variants the shader evaluates. Variants are baked as
	/// dependencies, so editing one of their sources makes the shader stale. The compiled shader is stored under an ID
	/// derived from its platform source, so an unchanged material set reuses it.
	async fn bake_assembled<'a>(&self, context: BakeContext<'a>, url: ResourceId<'a>) -> Result<(), LoadErrors> {
		// A compiled shader is only stored by the bake of its whole `.uber` resource. Its own ID reaches this handler
		// when a later bake of that resource replaced it, such as one that a newly stored material started while the
		// renderer still asked for the shader. The renderer requests the shader the newer bake names, so this request
		// was overtaken, not broken.
		if url.get_fragment().is_some() {
			log::info!(
				"Shader '{}' is no longer stored. The most likely cause is a newer bake of '{base}' that replaced it after a material was stored. Request '{base}' again for the shader it names now.",
				url.as_ref(),
				base = url.get_base().as_ref()
			);
			return Err(LoadErrors::RequestedNotStored);
		}
		let fail = |error: String| {
			context.error(shader_compilation_error_message(url.as_ref(), &error));
			LoadErrors::FailedToProcess
		};
		let generators = context.assembling_generators(url.as_ref())?;
		// Only the materials of a claiming generator's own domain can be arms of the shader, and each generator narrows
		// its domain's further, so a variant the shader can't evaluate is not an input of its bake.
		let mut ids = Vec::new();
		for (domain, generator) in &generators {
			let query = generator
				.assembled_query(url.as_ref(), Query::new("Variant").eq("domain", *domain))
				.map_err(fail)?;
			ids.extend(context.query_resources(query).await?);
		}
		ids.sort_unstable();
		let variants = context.bake_dependencies::<VariantModel>(&ids, 8).await?;

		let resource = assemble_shader(
			context,
			url.as_ref(),
			&generators,
			&ids,
			&variants,
			&format!("{}#shaders/", url.as_ref()),
		)
		.await?;
		context.store(ProcessedAsset::new(url, resource), &[]).await.map(drop)
	}

	/// Compiles, for DX12, one DXIL variant of every material shader for each distinct set of specialization constants
	/// the variants in the store give it, stores each shader's as a [`ShaderVariants`] at [`shader_variants_id`], and
	/// lists the shaders in a [`SpecializedShaders`] at `url`.
	///
	/// Variants are baked as dependencies, so editing one makes the variants stale. Each shader's program is generated
	/// again from its material's stored [`MaterialProgram`], as the material's bake generated it, and compiled once per
	/// set with the set's constants defined. Other platforms specialize shaders natively, so this bake fails there.
	async fn bake_shader_variants<'a>(
		&self,
		context: BakeContext<'a>,
		url: ResourceId<'a>,
	) -> Result<(), LoadErrors> {
		let fail = |error: String| {
			context.error(shader_compilation_error_message(url.as_ref(), &error));
			LoadErrors::FailedToProcess
		};
		if !PlatformShaderLanguage::current_platform().is_hlsl() {
			return Err(fail(format!(
				"Shader variants are baked only for DX12. The most likely cause is a bake that names '{}' on a platform whose shaders take specialization constants when pipelines are created. Leave it out; `shader_variants_resources` names it only where shaders compile to DXIL.",
				url.as_ref()
			)));
		}
		let mut ids = context.query_resources(Query::new("Variant")).await?;
		ids.sort_unstable();
		let variants = context.bake_dependencies::<VariantModel>(&ids, 8).await?;

		// Each variant with its material, owned here so the gathered sets below can borrow the shader IDs.
		let mut materials = Vec::with_capacity(variants.len());
		for (id, variant) in ids.iter().zip(&variants) {
			let read_error = |_| {
				fail(format!(
					"Failed to read variant '{id}' or its material. The most likely cause is a resource baked by another engine version. Bake again with `beld bake --force`."
				))
			};
			// Reading the variant's material makes it an input too, so a change to its program bakes the variants again.
			let variant = context.model(variant).await.map_err(read_error)?;
			let material = context.model(&variant.material).await.map_err(read_error)?;
			let shaders = material
				.shaders
				.iter()
				.map(|shader| (shader.stage, shader.shader.id().to_string()))
				.collect::<Vec<_>>();
			materials.push((variant, material, shaders));
		}
		let specialization_sets = materials
			.iter()
			.map(|(variant, material, shaders)| {
				let generator = context.program_generator(&material.domain)?;
				let values = variant.variable_values().collect::<Vec<_>>();
				Ok((
					shaders.iter().map(|(stage, id)| (*stage, id.as_str())).collect(),
					generator.specializations(&values, &mut context.parameter_recorder()),
				))
			})
			.collect::<Result<Vec<_>, LoadErrors>>()?;
		let gathered = gather_specializations(specialization_sets);

		for (shader, GatheredShader { stage, variant, sets }) in &gathered {
			let material = &materials[*variant].1;
			let generator = context.program_generator(&material.domain)?;
			let modules = load_program_modules(&context, generator).await.map_err(fail)?;
			let shader_fail = |error: String| {
				context.error(shader_compilation_error_message(shader, &error));
				LoadErrors::FailedToProcess
			};
			// The program is generated and prepared once, as the material's bake generated it, so each variant differs
			// from the stored shader only in the constants it defines.
			let graph = material.program.graph().map_err(shader_fail)?;
			let parameters = material.program.parameters();
			let embedded = embedded_programs(&context, generator, &shader_fail).await?;
			let embedded_materials = embedded.materials();
			let embedded = embedded.arms(&embedded_materials);
			let (program, settings) = match stage {
				ShaderTypes::ClosestHit => (
					generator.generate_hit(&graph, &parameters, &modules, &mut context.parameter_recorder()),
					closest_hit_material_stage(shader),
				),
				_ => {
					let generated = generator
						.generate(&graph, &parameters, &embedded, &modules, &mut context.parameter_recorder())
						.map_err(shader_fail)?;
					let (program, settings) = generated.ok_or_else(|| shader_fail("Material shader has no program. Its generator omitted this stage. Bake again with matching renderer settings.".into()))?;
					(Ok(Some(program)), settings.name(shader.to_string()))
				}
			};
			let Some(program) = program.map_err(shader_fail)? else {
				return Err(shader_fail(format!(
					"The program generator builds no {stage:?} program for shader '{shader}', which variants specialize. The most likely cause is a material baked with other renderer settings than this bake's. Bake again with `beld bake --force`."
				)));
			};
			let prepared = context.prepare_shader(program, &settings).map_err(shader_fail)?;
			let mut payload = Vec::new();
			let mut variants = Vec::with_capacity(sets.len());
			for constants in sets {
				let mut prepared = prepared.clone();
				prepared.define_hlsl_specialization(constants);
				let variant_id = format!("{}#{}", shader_variants_id(shader), variants.len());
				let (_, dxil) = context.compile_prepared(&variant_id, prepared).await.map_err(shader_fail)?;
				variants.push(ShaderVariant {
					constants: constants.clone(),
					offset: payload.len() as u32,
					size: dxil.len() as u32,
				});
				payload.extend_from_slice(&dxil);
			}
			store_model_owned(context, &shader_variants_id(shader), ShaderVariants { variants }, payload).await?;
		}

		let shaders = gathered.keys().map(|shader| Link::new(shader.to_string())).collect();
		context
			.store(ProcessedAsset::new(url, SpecializedShaders { shaders }), &[])
			.await
			.map(drop)
	}

	/// Reads the material's BEMX graph, generates its programs, and compiles and stores their shaders: the material's
	/// shader, when the generator builds one, then its closest-hit shader, when the generator builds one. It also
	/// returns the material's [`MaterialProgram`], which the shaders assembled at the end of the bake read.
	///
	/// The shaders are stored under the material's own ID with `#shader` and `#hit-shader` fragments, because the
	/// programs depend on the material's parameters as well as on the graph, so two materials sharing a graph may still
	/// need two shaders.
	async fn compile_graph(
		&self,
		context: BakeContext<'_>,
		material: ResourceId<'_>,
		generator: &dyn ProgramGenerator,
		path: ResourceId<'_>,
		parameters: &[MaterialParameter],
	) -> Result<(Vec<MaterialShader>, MaterialProgram), LoadErrors> {
		let source = context.resolve(path).await?;
		let format = path.get_asset_type();

		if format != "bemx" {
			context.error(format_args!(
				"Unknown material graph format '{format}' in '{}'. The most likely cause is a `graph` field that names a file other than a `.bemx` graph. See {}.",
				material.as_ref(),
				online_docs_url(BEMA_DOCS_PATH)
			));
			return Err(LoadErrors::FailedToProcess);
		}

		let shader_id = format!("{}#shader", material.as_ref());
		let compile_error = |error: String| {
			context.error(shader_compilation_error_message(&shader_id, &error));
			LoadErrors::FailedToProcess
		};

		let source = std::str::from_utf8(&source).map_err(|_| {
			compile_error(format!(
				"Material graph '{}' is not UTF-8 text. The most likely cause is a binary file saved with a `.bemx` extension.",
				path.as_ref()
			))
		})?;
		let graph = bemx::json::parse(source)
			.map_err(|error| compile_error(format!("Failed to read material graph '{}': {error}", path.as_ref())))?;
		let modules = load_program_modules(&context, generator).await.map_err(compile_error)?;
		let embedded = embedded_programs(&context, generator, &compile_error).await?;
		let embedded_materials = embedded.materials();
		let embedded = embedded.arms(&embedded_materials);
		let program = generator
			.generate(&graph, parameters, &embedded, &modules, &mut context.parameter_recorder())
			.map_err(compile_error)?;
		let hit_program = generator
			.generate_hit(&graph, parameters, &modules, &mut context.parameter_recorder())
			.map_err(compile_error)?;

		let hit_shader_id = format!("{}#hit-shader", material.as_ref());
		let hit_compile_error = |error: String| {
			context.error(shader_compilation_error_message(&hit_shader_id, &error));
			LoadErrors::FailedToProcess
		};
		let material_program = MaterialProgram::new(&graph, parameters).map_err(compile_error)?;
		// The two programs don't depend on each other, so they compile together.
		let shader = async {
			let Some((program, settings)) = program else {
				return Ok(None);
			};
			let mut prepared = context.prepare_shader(program, &settings.name(shader_id.clone())).map_err(compile_error)?;
			if let Some(producer) = generator.raster_producer() {
				let producer = context.bake_dependency::<Shader>(producer).await?;
				let producer = context.solve(producer).await.map_err(|error| compile_error(format!("{error:?}")))?;
				prepared.link_fragment(producer.resource()).map_err(compile_error)?;
			}
			let (shader, bytes) = context.compile_prepared(&shader_id, prepared).await.map_err(compile_error)?;
			store_shader(context, &shader_id, shader, bytes).await.map(Some)
		};
		let hit_shader = async {
			let Some(program) = hit_program else {
				return Ok(None);
			};
			let (shader, bytes) = context
				.compile_shader(program, closest_hit_material_stage(&hit_shader_id))
				.await
				.map_err(hit_compile_error)?;
			store_shader(context, &hit_shader_id, shader, bytes).await.map(Some)
		};
		let (shader, hit_shader) = std::future::join!(shader, hit_shader).await;

		Ok((shader?.into_iter().chain(hit_shader?).collect(), material_program))
	}
}

/// The cutoff a `"Mask"` material without `alpha_cutoff` tests its `opacity` against.
const DEFAULT_ALPHA_CUTOFF: f32 = 0.5;

/// Reads a `.bema` file's `alpha_mode`, `alpha_cutoff`, and `double_sided`, returning the alpha mode and sidedness the
/// file declares. A field the file leaves out keeps the value `alpha_mode` and `double_sided` give, which are a
/// variant's parent's, or a root material's defaults.
fn surface_coverage(asset: &Value, alpha_mode: AlphaMode, double_sided: bool) -> Result<(AlphaMode, bool), String> {
	let cutoff = match asset.get("alpha_cutoff") {
		None => match alpha_mode {
			AlphaMode::Mask(cutoff) => cutoff,
			AlphaMode::Opaque | AlphaMode::Blend => DEFAULT_ALPHA_CUTOFF,
		},
		Some(cutoff) => cutoff
			.as_f64()
			.filter(|cutoff| (0.0..=1.0).contains(cutoff))
			.ok_or_else(|| {
				format!(
					"its `alpha_cutoff` {cutoff} is not a number from 0 to 1. The most likely cause is an opacity written as a percentage or a string. Write the cutoff as a number from 0 to 1, such as 0.5."
				)
			})? as f32,
	};
	let alpha_mode = match asset.get("alpha_mode") {
		None => match alpha_mode {
			AlphaMode::Mask(_) => AlphaMode::Mask(cutoff),
			other => other,
		},
		Some(mode) => match mode.as_str() {
			Some("Opaque") => AlphaMode::Opaque,
			Some("Mask") => AlphaMode::Mask(cutoff),
			Some("Blend") => AlphaMode::Blend,
			_ => {
				return Err(format!(
					"its `alpha_mode` {mode} is not `\"Opaque\"`, `\"Mask\"`, or `\"Blend\"`. The most likely cause is a misspelt mode or the removed `transparency` field's `true`. Set `alpha_mode` to one of the three."
				));
			}
		},
	};
	let double_sided = match asset.get("double_sided") {
		None => double_sided,
		Some(Value::Bool(double_sided)) => *double_sided,
		Some(value) => {
			return Err(format!(
				"its `double_sided` {value} is not `true` or `false`. The most likely cause is a quoted Boolean. Write `true` or `false` without quotes."
			));
		}
	};
	Ok((alpha_mode, double_sided))
}

/// Reads a `.bema` file's `displacement_bound`, the longest offset, in meters, that a graph which `displaces` moves a
/// vertex by, or zero for a graph that doesn't. A field the file leaves out keeps `inherited`, a variant's parent's
/// bound, and a root material that displaces must write it.
fn displacement_bound(asset: &Value, displaces: bool, inherited: Option<f32>) -> Result<f32, String> {
	let docs = crate::online_docs_url("reference/assets/bema#material-files");
	match (asset.get("displacement_bound"), displaces) {
		(None, false) => Ok(0.0),
		(None, true) => inherited.ok_or_else(|| {
			format!(
				"its graph sets `displacement`, but it has no `displacement_bound`. The most likely cause is a material that animates its vertices without saying how far they move. Set `displacement_bound` to the longest offset the graph computes, in meters. See {docs}."
			)
		}),
		(Some(_), false) => Err(format!(
			"it sets `displacement_bound`, but its graph sets no `displacement`. The most likely cause is a bound left over after the graph stopped displacing, or a graph that names another surface. Remove `displacement_bound`, or connect the surface's `displacement`. See {docs}."
		)),
		(Some(bound), true) => bound
			.as_f64()
			.filter(|bound| bound.is_finite() && *bound >= 0.0)
			.map(|bound| bound as f32)
			.ok_or_else(|| {
				format!(
					"its `displacement_bound` {bound} is not a number of meters, 0 or more. The most likely cause is a bound written as a string or a negative number. Write the longest offset the graph computes, such as 0.25."
				)
			}),
	}
}

/// Reads one entry of a `.bema` file's `variables`: the parameter it declares, its data type, and its value.
fn material_variable(variable: &Value) -> Result<(MaterialParameter, (&str, &Value)), String> {
	let name = variable["name"]
		.as_str()
		.ok_or("a variable has no `name`. The most likely cause is a variable written without one.")?;
	let data_type = variable["data_type"].as_str().ok_or_else(|| {
		format!("variable '{name}' has no `data_type`. The most likely cause is a variable written without one.")
	})?;
	// Values are compiled into the program unless the variable asks to change at runtime.
	let dynamic = match variable.get("type").map(Value::as_str) {
		None | Some(Some("Static")) => false,
		Some(Some("Dynamic")) => true,
		Some(_) => {
			return Err(format!(
				"variable '{name}' has a `type` other than `Static` or `Dynamic`. The most likely cause is a misspelt binding."
			));
		}
	};

	let kind = match ParameterKind::from_data_type(data_type, dynamic) {
		Some(kind) => kind,
		None if data_type == "Texture2D" => {
			return Err(format!(
				"texture variable '{name}' is `Dynamic`. The most likely cause is a `type` copied from a value variable; only `float`, `vec2f`, `vec3f`, and `vec4f` variables can change at runtime."
			));
		}
		None => {
			return Err(format!(
				"variable '{name}' has the unsupported data type '{data_type}'. The most likely cause is a type other than `float`, `vec2f`, `vec3f`, `vec4f`, or `Texture2D`."
			));
		}
	};

	let value = variable
		.get("value")
		.filter(|value| !value.is_null())
		.ok_or_else(|| format!("variable '{name}' has no `value`. The most likely cause is a variable written without one."))?;

	Ok((
		MaterialParameter {
			name: name.to_string(),
			kind,
		},
		(data_type, value),
	))
}

/// Runs `requests` with at most `limit` in flight and returns their results in input order once all have finished.
///
/// The first error in input order wins, after every request has completed.
async fn buffered_in_order<T, E>(
	requests: impl Iterator<Item = impl Future<Output = Result<T, E>>>,
	limit: usize,
) -> Result<Vec<T>, E> {
	use utils::r#async::StreamExt as _;

	utils::r#async::stream::iter(requests)
		.buffered(limit)
		.collect::<Vec<_>>()
		.await
		.into_iter()
		.collect()
}

impl AssetHandler for BEMAAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		matches!(r#type, "bema" | "uber" | "variants")
	}

	fn classes(&self, r#type: &str) -> &'static [&'static str] {
		// Assembled shaders and shader variants have no source files.
		if r#type == "bema" { &["Material", "Variant"] } else { &[] }
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> Result<(), LoadErrors> {
		// Assembled shaders and shader variants have no asset: the renderer names them, and the bake gathers them from
		// the stored materials.
		match url.get_asset_type() {
			"uber" => return self.bake_assembled(context, url).await,
			"variants" => return self.bake_shader_variants(context, url).await,
			_ => {}
		}

		let data = context.resolve(url).await?;
		let asset = asset::parse_json(std::str::from_utf8(&data).map_err(|_| LoadErrors::FailedToProcess)?)
			.map_err(|_| LoadErrors::FailedToProcess)?;

		if asset.get("parent").is_none() {
			self.bake_material(context, url, &asset).await
		} else {
			Self::bake_variant(context, url, &asset).await
		}
	}
}

/// Returns the closest-hit generation settings shared by authored and generated materials' hit shaders.
fn closest_hit_material_stage(name: &str) -> ShaderGenerationSettings {
	ShaderGenerationSettings::closest_hit().name(name.to_string())
}

/// Bounds concurrent generated-material shader compiles so platform compiler processes do not oversubscribe the machine.
const GENERATED_SHADER_COMPILE_CONCURRENCY: usize = 4;

/// The `GeneratedMaterial` struct describes one importer material whose shader, textures, and variant are generated.
pub(crate) struct GeneratedMaterial {
	/// The material and variant are stored as `<base_id>.material` and `<base_id>.variant`.
	pub(crate) base_id: String,
	/// The material. Its `images` index the container's image IDs.
	pub(crate) material: ImportedMaterial,
}

/// The `MaterialSource` enum tells [`resolve_container_materials`] where one glTF or FBX material's variant comes from.
pub(crate) enum MaterialSource {
	/// A BEAD sidecar names an authored variant, which bakes as a dependency.
	Override(String),
	/// A BEAD sidecar describes the variant itself. It is stored as `id`, the ID the generated material's variant would
	/// have.
	Inline { id: String, binding: InlineBinding },
	/// The importer describes the material as a BEMX graph, which is generated.
	Generated(GeneratedMaterial),
}

impl MaterialSource {
	/// Maps what a sidecar binds a material to into its source, generating the material with `generate` when nothing
	/// binds it. `base_id` is the generated material's ID without the `.variant` suffix, which inline variants share.
	///
	/// `binding` comes from [`material_binding`]; a malformed binding is reported with `container_id` and fails.
	pub(crate) fn new(
		context: BakeContext<'_>,
		container_id: ResourceId<'_>,
		binding: Result<Option<MaterialBinding>, String>,
		base_id: String,
		generate: impl FnOnce(String) -> Result<Self, LoadErrors>,
	) -> Result<Self, LoadErrors> {
		match binding {
			Ok(Some(MaterialBinding::Asset(id))) => Ok(Self::Override(id)),
			Ok(Some(MaterialBinding::Inline(binding))) => Ok(Self::Inline {
				id: format!("{base_id}.variant"),
				binding,
			}),
			Ok(None) => generate(base_id),
			Err(problem) => {
				context.error(format_args!(
					"Invalid material binding in the sidecar settings of '{}': {problem} See {}.",
					container_id.as_ref(),
					online_docs_url(MATERIAL_BINDINGS_DOCS_PATH)
				));
				Err(LoadErrors::FailedToProcess)
			}
		}
	}
}

/// Bounds concurrent BEAD material override bakes.
const OVERRIDE_BAKE_CONCURRENCY: usize = 8;

/// Resolves the variants of a container's materials, in the order given.
///
/// glTF and FBX importers call this once per container. Overrides bake as dependencies, inline variants resolve their
/// files and bake their parents, and the other materials are generated through [`store_generated_materials`]; all three
/// run concurrently. `image_ids` holds the resource ID of each container image, indexed by the materials' `images`.
///
/// Next, reference the returned variants from the container's mesh primitives.
pub(crate) async fn resolve_container_materials(
	context: BakeContext<'_>,
	container_id: ResourceId<'_>,
	image_ids: &[String],
	materials: Vec<MaterialSource>,
) -> Result<Vec<Link<VariantModel>>, LoadErrors> {
	/// Which of the three lists below holds each material, in material order.
	#[derive(Clone, Copy)]
	enum Origin {
		Override,
		Inline,
		Generated,
	}

	let mut origins = Vec::with_capacity(materials.len());
	let mut overrides = Vec::new();
	let mut inline = Vec::new();
	let mut generated = Vec::new();

	for material in materials {
		match material {
			MaterialSource::Override(id) => {
				origins.push(Origin::Override);
				overrides.push(id);
			}
			MaterialSource::Inline { id, binding } => {
				origins.push(Origin::Inline);
				inline.push((id, binding));
			}
			MaterialSource::Generated(material) => {
				origins.push(Origin::Generated);
				generated.push(material);
			}
		}
	}

	let inline_requests = inline
		.iter()
		.map(|(id, binding)| bake_inline_variant(context, container_id, id, binding));

	let (overridden, inline, generated) = std::future::join!(
		context.bake_dependencies::<VariantModel>(&overrides, OVERRIDE_BAKE_CONCURRENCY),
		buffered_in_order(inline_requests, OVERRIDE_BAKE_CONCURRENCY),
		store_generated_materials(context, container_id, image_ids, generated),
	)
	.await;

	let (mut overridden, mut inline, mut generated) = (overridden?.into_iter(), inline?.into_iter(), generated?.into_iter());

	// Put the variants back in material order.
	origins
		.into_iter()
		.map(|origin| match origin {
			Origin::Override => overridden.next(),
			Origin::Inline => inline.next(),
			Origin::Generated => generated.next(),
		})
		.collect::<Option<Vec<_>>>()
		.ok_or(LoadErrors::FailedToProcess)
}

/// Generates and stores the variants of a container's generated materials, in the order given.
///
/// Every image the materials sample is linked once, so its bake starts here and the variants don't wait for it, while
/// materials whose graphs match share one compiled shader.
async fn store_generated_materials(
	context: BakeContext<'_>,
	container_id: ResourceId<'_>,
	image_ids: &[String],
	materials: Vec<GeneratedMaterial>,
) -> Result<Vec<Link<VariantModel>>, LoadErrors> {
	if materials.is_empty() {
		return Ok(Vec::new());
	}

	// Imported materials are scene surfaces.
	let generator = context.program_generator(WORLD_DOMAIN)?;

	// Each sampled image is linked once, in first-use order, however many materials sample it.
	let mut linked_images: Vec<(u32, Link<crate::resources::image::Image>)> = Vec::new();

	for &image_index in materials.iter().flat_map(|generated| &generated.material.images) {
		if !linked_images.iter().any(|(linked, _)| *linked == image_index) {
			let id = image_ids.get(image_index as usize).ok_or(LoadErrors::FailedToProcess)?;
			linked_images.push((image_index, context.link(id)));
		}
	}

	let imported = materials.iter().map(|generated| &generated.material).collect::<Vec<_>>();

	let shaders = store_generated_shaders(context, generator, container_id, &imported).await?;

	let mut variants = Vec::with_capacity(materials.len());

	for (generated, (shaders, program)) in materials.into_iter().zip(shaders) {
		let variables = generated
			.material
			.images
			.iter()
			.enumerate()
			.map(|(slot, image_index)| {
				let image = linked_images
					.iter()
					.find(|(linked, _)| linked == image_index)
					.map(|(_, link)| link.clone())
					.expect("every sampled image was linked");

				VariantVariableModel {
					name: material_texture_parameter_name(slot),
					r#type: "Texture2D".to_string(),
					value: ValueModel::Image(image),
					dynamic: false,
				}
			})
			.collect();

		variants.push(store_generated_variant(context, generated, shaders, program, variables).await?);
	}

	Ok(variants)
}

/// Stores one generated material, which evaluates with `shaders` and keeps `program` for the assembled shaders, and its
/// variant.
async fn store_generated_variant(
	context: BakeContext<'_>,
	GeneratedMaterial { base_id, material }: GeneratedMaterial,
	shaders: Vec<MaterialShader>,
	program: MaterialProgram,
	variables: Vec<VariantVariableModel>,
) -> Result<Link<VariantModel>, LoadErrors> {
	let (alpha_mode, double_sided) = (material.alpha_mode, material.double_sided);

	let model = MaterialModel {
		double_sided,
		alpha_mode,
		// Imported materials come from formats with no displacement, so they never move their vertices.
		displacement_bound: 0.0,
		domain: WORLD_DOMAIN.to_string(),
		shaders,
		parameters: Vec::new(),
		program,
	};

	let material_id = format!("{base_id}.material");
	let model = context
		.store(ProcessedAsset::new(ResourceId::new(&material_id), model), &[])
		.await?;

	let variant = VariantModel {
		material: model.into(),
		domain: WORLD_DOMAIN.to_string(),
		variables,
		alpha_mode,
		double_sided,
		displacement_bound: 0.0,
	};

	let variant_id = format!("{base_id}.variant");
	let variant = context
		.store(ProcessedAsset::new(ResourceId::new(&variant_id), variant), &[])
		.await?;

	Ok(variant.into())
}

/// Declares the texture parameters a generated material binds: one per image, named by slot.
fn generated_material_parameters(material: &ImportedMaterial) -> Vec<MaterialParameter> {
	(0..material.images.len())
		.map(|slot| MaterialParameter {
			name: material_texture_parameter_name(slot),
			kind: ParameterKind::Texture,
		})
		.collect()
}

/// Compiles each distinct generated shader once and stores it under an ID derived from its compile inputs, with the
/// closest-hit shader beside it when the generator builds one.
///
/// Returns the shader references of each entry in `materials`, in order: its shader, if the generator builds one, then
/// its hit shader, if any, and the [`MaterialProgram`] the assembled shaders read.
///
/// The ID hashes the lowered platform source and the compiler identity, so a later bake of the same container reuses
/// the stored binary while a change to the graph, program generator, BESL backend, settings, or toolchain compiles
/// again.
async fn store_generated_shaders(
	context: BakeContext<'_>,
	generator: &dyn ProgramGenerator,
	container_id: ResourceId<'_>,
	materials: &[&ImportedMaterial],
) -> Result<Vec<(Vec<MaterialShader>, MaterialProgram)>, LoadErrors> {
	// Every generated shader of a container shares one compiler name, so the name never depends on the key it feeds.
	let compiler_name = format!("{}#shaders", container_id.as_ref());

	let compile_error = |error: String| {
		context.error(shader_compilation_error_message(&compiler_name, &error));
		LoadErrors::FailedToProcess
	};

	let compiler_identity = context.shader_compiler_identity().await.map_err(compile_error)?;
	let compiler_identity = compiler_identity.as_str();
	let modules = load_program_modules(&context, generator).await.map_err(compile_error)?;
	let embedded = embedded_programs(&context, generator, &compile_error).await?;
	let embedded_materials = embedded.materials();
	let embedded = embedded.arms(&embedded_materials);

	// Generated materials are hit the same way as authored ones; the generator picks their evaluation stage.
	let hit_settings = closest_hit_material_stage(&compiler_name);

	// Graph hashes skip generating repeated graphs; cache keys also merge distinct graphs that lower to the same source.
	let mut unique_by_graph: HashMap<u64, usize> = HashMap::new();
	let mut unique_by_key: HashMap<u64, usize> = HashMap::new();
	let mut unique = Vec::new();
	let mut unique_index_per_material = Vec::with_capacity(materials.len());

	for &material in materials {
		// Only the graph and its texture count reach the program; images, names, sidedness, and alpha mode stay in
		// the material resource.
		let graph = serde_json::to_vec(&(&material.graph, material.images.len())).map_err(|_| LoadErrors::FailedToProcess)?;
		let graph_hash = crate::resource::compression::payload_hash(&graph);

		let index = match unique_by_graph.entry(graph_hash) {
			Entry::Occupied(entry) => *entry.get(),
			Entry::Vacant(entry) => {
				let parameters = generated_material_parameters(material);
				// Every material keeps its program for the shaders assembled after the bake. Without an evaluation shader,
				// equal programs are what make two materials share an entry.
				let material_program = MaterialProgram::new(&material.graph, &parameters).map_err(compile_error)?;
				let (prepared, key) = match generator
					.generate(
						&material.graph,
						&parameters,
						&embedded,
						&modules,
						&mut context.parameter_recorder(),
					)
					.map_err(compile_error)?
				{
					Some((program, settings)) => {
						let settings = settings.name(compiler_name.clone());
						let prepared = context.prepare_shader(program, &settings).map_err(compile_error)?;
						let key = prepared.cache_key(compiler_identity);
						(Some(prepared), key)
					}
					None => (None, material_program.identity),
				};
				// Graphs that lower to the same evaluation source compute the same surface, so their hit shaders match too;
				// the hit shader is generated from the same graph and parameters.
				let hit = generator
					.generate_hit(&material.graph, &parameters, &modules, &mut context.parameter_recorder())
					.map_err(compile_error)?
					.map(|program| context.prepare_shader(program, &hit_settings))
					.transpose()
					.map_err(compile_error)?;

				*entry.insert(*unique_by_key.entry(key).or_insert_with(|| {
					unique.push((key, prepared, hit, material_program));
					unique.len() - 1
				}))
			}
		};

		unique_index_per_material.push(index);
	}

	let requests = unique.into_iter().map(|(key, prepared, hit, program)| async move {
		let mut shaders = Vec::with_capacity(2);
		if let Some(prepared) = prepared {
			let shader_id = format!("{}#shaders/{key:016x}", container_id.as_ref());
			shaders.push(store_generated_shader(context, &shader_id, prepared).await?);
		}
		if let Some(hit) = hit {
			let hit_key = hit.cache_key(compiler_identity);
			let hit_shader_id = format!("{}#hit-shaders/{hit_key:016x}", container_id.as_ref());
			shaders.push(store_generated_shader(context, &hit_shader_id, hit).await?);
		}
		Ok::<_, LoadErrors>((shaders, program))
	});

	// Ordered buffering keeps the stored shader order deterministic while platform compiler processes overlap.
	let unique_shaders = buffered_in_order(requests, GENERATED_SHADER_COMPILE_CONCURRENCY).await?;

	Ok(unique_index_per_material
		.into_iter()
		.map(|index| unique_shaders[index].clone())
		.collect())
}

/// Assembles the shader `assembled`, a `.uber` resource ID a renderer names, from the material variants `variants`,
/// whose IDs are `ids`, and stores its compiled code under `shader_prefix` followed by the code's cache key.
///
/// `generators` are the ones [`BakeContext::assembling_generators`] returns for `assembled`. They decide which
/// variants become arms; a variant of a domain none of them draws is left out. The store-wide bake of a `.uber` resource passes every variant the store holds, and an impostor bake only
/// its model's, so the impostor never depends on shaders assembled from the model's own outputs.
pub(crate) async fn assemble_shader(
	context: BakeContext<'_>,
	assembled: &str,
	generators: &[(&str, &dyn ProgramGenerator)],
	ids: &[String],
	variants: &[Link<VariantModel>],
	shader_prefix: &str,
) -> Result<AssembledShader, LoadErrors> {
	let fail = |error: String| {
		context.error(shader_compilation_error_message(assembled, &error));
		LoadErrors::FailedToProcess
	};
	// A variant of a domain no claiming generator draws is no arm of the shader.
	let generator_of = |domain: &str| {
		let claiming = generators.iter().find(|(claimed, _)| *claimed == domain);
		claiming.map(|(_, generator)| *generator)
	};
	let mut programs = Vec::with_capacity(variants.len());
	for (id, variant) in ids.iter().zip(variants) {
		let claimed = |domain: &str| generator_of(domain).is_some();
		programs.extend(VariantProgram::read(&context, id, variant, claimed, &fail).await?);
	}
	let materials = programs.iter().map(VariantProgram::material).collect::<Vec<_>>();

	// Each material is keyed by the generator of its own domain.
	let by_key = arms_by_key(&materials, |material| {
		let generator = generator_of(material.domain).expect("Unclaimed domain. Its variant was read without a generator.");
		generator.assembled_key(assembled, material)
	})
	.map_err(fail)?;
	// The generator of the first domain builds the shader from every domain's arms.
	let generator = generators[0].1;
	let keys = by_key.keys().copied().collect::<Vec<_>>();
	let key_literals = keys.iter().map(u32::to_string).collect::<Vec<_>>();
	let arms = key_literals
		.iter()
		.zip(by_key.values())
		.map(|(key, material)| AssembledArm { key, material: &materials[*material] })
		.collect::<Vec<_>>();

	let modules = load_program_modules(&context, generator).await.map_err(fail)?;
	let (program, settings) = generator
		.generate_assembled(assembled, &arms, &modules, &mut context.parameter_recorder())
		.map_err(fail)?;
	let prepared = context.prepare_shader(program, &settings).map_err(fail)?;
	let compiler_identity = context.shader_compiler_identity().await.map_err(fail)?;
	let shader_id = format!("{shader_prefix}{:016x}", prepared.cache_key(&compiler_identity));
	let shader = store_generated_shader(context, &shader_id, prepared).await?.shader;

	Ok(AssembledShader { shader, keys })
}

/// Compiles and stores one generated shader under `shader_id`, unless a stored one can be reused.
async fn store_generated_shader(
	context: BakeContext<'_>,
	shader_id: &str,
	prepared: PreparedBeslShader,
) -> Result<MaterialShader, LoadErrors> {
	// A stored shader under this key came from the same platform source and compiler, so compiling again cannot
	// change it. This is what keeps iterating on a mesh from waiting on the platform compiler.
	if let Some(stored) = context.reusable_resource(ResourceId::new(shader_id)).await {
		let stage = crate::from_slice::<Shader>(stored.resource())
			.map_err(|_| LoadErrors::FailedToProcess)?
			.stage;
		return Ok(MaterialShader {
			stage,
			shader: stored.into(),
		});
	}

	let (shader, shader_bytes) = context.compile_prepared(shader_id, prepared).await.map_err(|error| {
		context.error(shader_compilation_error_message(shader_id, &error));
		LoadErrors::FailedToProcess
	})?;

	store_shader(context, shader_id, shader, shader_bytes).await
}

/// Stores a material's compiled `shader` as `shader_id` and returns how the material names it: its stage and its ID.
async fn store_shader<T: compio::buf::IoBuf>(
	context: BakeContext<'_>,
	shader_id: &str,
	shader: Shader,
	bytes: T,
) -> Result<MaterialShader, LoadErrors> {
	let stage = shader.stage;
	let shader = store_model_owned(context, shader_id, shader, bytes).await?;
	Ok(MaterialShader { stage, shader })
}

/// Fails a material of `alpha_mode` whose graph `reads_backdrop`, the scene behind its surface, unless it blends: only
/// the transparent phase has the opaque scene drawn behind its surfaces.
fn backdrop_needs_blending(reads_backdrop: bool, alpha_mode: AlphaMode) -> Result<(), String> {
	if !reads_backdrop || matches!(alpha_mode, AlphaMode::Blend) {
		return Ok(());
	}

	Err("its graph reads `scenecolor` or `sceneposition`, but its `alpha_mode` isn't `\"Blend\"`. The most likely cause is a water or glass graph given to an opaque material, or a variant that turns a blended parent opaque. Set `alpha_mode` to `\"Blend\"`.".to_string())
}

/// The `VariantSource` enum is where a variant [`variant_model`] builds is written, which sets the rules its values
/// follow.
#[derive(Clone, Copy, PartialEq)]
enum VariantSource {
	/// A `.bema` variant file, which must list every static parameter.
	File,
	/// An inline variant in a model sidecar. A static parameter without a value keeps the parent's, and a string is
	/// always an asset ID, so it is only a value for a `Texture2D` parameter.
	Inline,
}

/// Builds the variant of `material` whose values `value_of` gives by parameter name, and whose coverage fields `asset`
/// holds, as `.bema` variant files and inline sidecar variants both describe them.
///
/// A dynamic parameter without a value keeps the parent's default; a static one follows the rules of `source`.
/// Problems are reported through `invalid`.
async fn variant_model<'v>(
	context: BakeContext<'_>,
	material: Link<MaterialModel>,
	value_of: &dyn Fn(&str) -> Option<&'v Value>,
	asset: &Value,
	source: VariantSource,
	invalid: &dyn Fn(&str) -> LoadErrors,
) -> Result<VariantModel, LoadErrors> {
	let material_repr = context.model(&material).await?;
	let value_requests = material_repr.parameters.iter().map(|parameter| async move {
		let value = value_of(&parameter.name);
		if value.is_none() && (parameter.dynamic || source == VariantSource::Inline) {
			return Ok(parameter.value.clone());
		}
		if source == VariantSource::Inline && parameter.r#type != "Texture2D" && value.is_some_and(Value::is_string) {
			return Err(invalid(&format!(
				"its variable '{}' names a file, but the parent's parameter is a `{}`, not a `Texture2D`. The most likely cause is a texture bound to a value parameter, or a named color, which inline variants read as a file name. Write the value as a number or an array of numbers.",
				parameter.name, parameter.r#type
			)));
		}
		let value = value.ok_or_else(|| {
			invalid(&format!(
				"it gives no `value` for the parent's static variable '{}'. The most likely cause is a variable left out of the variant or written without a value.",
				parameter.name
			))
		})?;
		resolve_value(context, &parameter.r#type, value, invalid).await
	});
	let values = buffered_in_order(value_requests, 8).await?;
	let variables = material_repr
		.parameters
		.iter()
		.zip(values)
		.map(|(parameter, value)| VariantVariableModel {
			value,
			name: parameter.name.clone(),
			r#type: parameter.r#type.clone(),
			dynamic: parameter.dynamic,
		})
		.collect();
	// A variant keeps each of its material's coverage settings it leaves out.
	let (alpha_mode, double_sided) =
		surface_coverage(asset, material_repr.alpha_mode, material_repr.double_sided).map_err(|problem| invalid(&problem))?;
	backdrop_needs_blending(material_repr.program.reads_backdrop, alpha_mode).map_err(|problem| invalid(&problem))?;
	let displacement_bound = displacement_bound(
		asset,
		material_repr.program.displaces,
		Some(material_repr.displacement_bound),
	)
	.map_err(|problem| invalid(&problem))?;

	Ok(VariantModel {
		material,
		domain: material_repr.domain,
		variables,
		alpha_mode,
		double_sided,
		displacement_bound,
	})
}

/// Resolves an inline sidecar variant and stores it as `id`: looks up each variable's candidate files, picks the first
/// `select` rule whose required variables resolved, and builds the variant of that rule's parent.
///
/// Every candidate it looks up becomes a bake dependency, present or missing, so adding an earlier candidate later
/// rebakes the container. Variables that don't resolve keep the parent's value.
async fn bake_inline_variant(
	context: BakeContext<'_>,
	container_id: ResourceId<'_>,
	id: &str,
	binding: &InlineBinding,
) -> Result<Link<VariantModel>, LoadErrors> {
	let mut resolved = Vec::with_capacity(binding.variables.len());

	for (name, value) in &binding.variables {
		let value = match value {
			BindingValue::Literal(value) => Some(value.clone()),
			BindingValue::Candidates(candidates) => {
				let mut chosen = None;
				for candidate in candidates {
					if context.source_exists(ResourceId::new(candidate)).await? {
						chosen = Some(Value::String(candidate.clone()));
						break;
					}
				}
				log::trace!("Material '{id}' variable '{name}' resolved to {chosen:?} from {candidates:?}.");
				chosen
			}
		};
		resolved.push((name.as_str(), value));
	}

	let value_of = |name: &str| {
		resolved
			.iter()
			.find(|(variable, _)| *variable == name)
			.and_then(|(_, value)| value.as_ref())
	};

	let Some(rule) = binding
		.rules
		.iter()
		.find(|rule| rule.requires.iter().all(|name| value_of(name).is_some()))
	else {
		context.error(format_args!(
			"No `select` rule of `asset.\"{}\"` matches material '{id}' of '{}'. The most likely cause is that every rule `requires` a variable whose files don't exist next to the model. Add a last rule without `requires`. See {}.",
			binding.key,
			container_id.as_ref(),
			online_docs_url(MATERIAL_BINDINGS_DOCS_PATH)
		));
		return Err(LoadErrors::FailedToProcess);
	};

	let material = context.bake_dependency(&rule.parent).await?;
	let invalid = |problem: &str| {
		context.error(format_args!(
			"Invalid inline variant `asset.\"{}\"` for material '{id}' of '{}': {problem} See {}.",
			binding.key,
			container_id.as_ref(),
			online_docs_url(MATERIAL_BINDINGS_DOCS_PATH)
		));
		LoadErrors::FailedToProcess
	};
	let variant = variant_model(context, material, &value_of, &rule.coverage, VariantSource::Inline, &invalid).await?;

	store_model::<VariantModel>(context, id, variant, &[]).await
}

/// Reports why a `.bema` file of the given `kind`, such as `"material"`, can't bake, and returns the load error.
fn report_invalid(context: BakeContext<'_>, kind: &str, url: ResourceId<'_>, problem: &str) -> LoadErrors {
	context.error(format_args!(
		"Invalid {kind} '{}': {problem} See {}.",
		url.as_ref(),
		online_docs_url(BEMA_DOCS_PATH)
	));
	LoadErrors::FailedToProcess
}

/// Resolves a material parameter value based on its type, reporting through `invalid` a value that isn't one of
/// `data_type`.
async fn resolve_value(
	context: BakeContext<'_>,
	data_type: &str,
	value: &Value,
	invalid: &dyn Fn(&str) -> LoadErrors,
) -> Result<ValueModel, LoadErrors> {
	let value = match data_type {
		"vec4f" => vector::<4>(value).map(ValueModel::Vector4),
		"vec3f" => vector::<3>(value).map(ValueModel::Vector3),
		"vec2f" => vector::<2>(value).map(ValueModel::Vector2),
		"float" => value.as_f64().map(|value| ValueModel::Scalar(value as f32)).ok_or_else(|| {
			format!("the `float` value {value} is not a number. The most likely cause is a quoted number or a color name.")
		}),
		"Texture2D" => match value.as_str() {
			Some(image) => Ok(ValueModel::Image(context.link(image))),
			None => Err(format!(
				"the `Texture2D` value {value} is not an asset ID. The most likely cause is a value written for another data type."
			)),
		},
		data_type => Err(format!("the data type '{data_type}' has no values.")),
	};

	value.map_err(|problem| invalid(&problem))
}

/// Reads a `vec2f`, `vec3f`, or `vec4f` value: a named color or an array of `N` numbers.
fn vector<const N: usize>(value: &Value) -> Result<[f32; N], String> {
	if let Some(name) = value.as_str() {
		let color = match name {
			"Red" => [1f32, 0f32, 0f32, 1f32],
			"Green" => [0f32, 1f32, 0f32, 1f32],
			"Blue" => [0f32, 0f32, 1f32, 1f32],
			"Purple" => [1f32, 0f32, 1f32, 1f32],
			"White" => [1f32, 1f32, 1f32, 1f32],
			"Black" => [0f32, 0f32, 0f32, 1f32],
			_ => [1f32, 0f32, 1f32, 1f32],
		};

		return Ok(std::array::from_fn(|index| color[index]));
	}

	let components = value
		.as_array()
		.filter(|components| components.len() == N)
		.and_then(|components| components.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
		.ok_or_else(|| {
			format!(
				"the value {value} is neither a color name nor an array of {N} numbers. The most likely cause is an array with the wrong number of components."
			)
		})?;

	Ok(std::array::from_fn(|index| components[index] as f32))
}

const BEMA_DOCS_PATH: &str = "reference/assets/bema";

/// The material domain of the scene renderer, which every material a glTF or FBX file describes belongs to.
pub const WORLD_DOMAIN: &str = "World";

#[cfg(test)]
pub mod tests;

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::Value;

mod binding;

use binding::{BindingValue, InlineBinding, MATERIAL_BINDINGS_DOCS_PATH};
pub(crate) use binding::{MaterialBinding, TemplateScope, material_binding};

use super::super::{
	ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
	manager::AssetManager,
	store_model, store_model_owned,
};
use crate::asset::handler::implementations::shaders::besl::shader_compilation_error_message;
use crate::formats::bemx::{self, import::ImportedMaterial, material_texture_parameter_name, material_texture_slot};
use crate::resource::storage_backend::Query;
use crate::shader::program::{
	AssembledArm, AssembledMaterial, MaterialParameter, ParameterKind, PreparedBeslShader, ProgramGenerator, ProgramModules,
	uses,
};
use crate::{
	Link, ProcessedAsset, asset,
	r#async::spawn_cpu_task,
	online_docs_url, resource,
	resources::shading::material::{
		AssembledShader, MaterialModel, MaterialProgram, MaterialShader, ParameterModel, ProgramParameter, RenderModel, Shader, ShaderVariant,
		ShaderVariants, SpecializationConstant, SpecializedShaders, ValueModel, VariantModel, VariantVariableModel,
	},
	shader::{
		besl::backends::platform::{PlatformShaderCompiler, PlatformShaderLanguage},
		generator::ShaderGenerationSettings,
	},
	types::{AlphaMode, ShaderTypes},
};
