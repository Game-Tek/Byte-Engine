//! Renders debug thumbnails of baked images, materials, and meshes on the GPU.
//!
//! The thumbnail asset handler reads what a thumbnail shows, turns it into a [`ThumbnailRequest`] here on the asset
//! workers, and hands it to a [`ThumbnailRenderer`], whose GPU worker draws it. See
//! [thumbnails](/docs/reference/assets#thumbnails) for what each kind shows.

mod gpu;
pub(crate) mod material;

use std::{fmt, ops::Range};

use crate::{
	StreamDescription,
	processing::gpu_worker::{GpuWorker, GpuWorkerError},
	resources::{
		geometry::mesh::Mesh,
		image::Image,
		thumbnail::{THUMBNAIL_EXTENT, THUMBNAIL_RGBA_BYTES},
	},
	types::{Formats, Gamma, Streams, VertexSemantics},
};

/// The `ThumbnailError` struct reports why a thumbnail couldn't be drawn, as a sentence for the bake's log.
#[derive(Debug)]
pub(crate) struct ThumbnailError(String);

impl fmt::Display for ThumbnailError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		formatter.write_str(&self.0)
	}
}

impl std::error::Error for ThumbnailError {}

impl From<GpuWorkerError> for ThumbnailError {
	fn from(error: GpuWorkerError) -> Self {
		struct Described(GpuWorkerError);
		impl fmt::Display for Described {
			fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
				self.0.describe("thumbnail", formatter)
			}
		}
		Self(Described(error).to_string())
	}
}

impl From<String> for ThumbnailError {
	fn from(message: String) -> Self {
		Self(message)
	}
}

/// The `TextureMode` enum says how a texture thumbnail shows an image's texels; it mirrors `mode` in `texture.besl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum TextureMode {
	/// The texels are shown as stored: encoded color, or data whose values show as they are.
	AsStored = 0,
	/// The GPU decodes the texels to linear light, which the kernel encodes again.
	EncodeColor = 1,
	/// Two channels are a tangent-space normal map's x and y.
	NormalMap = 2,
	/// Floating-point light, compressed with Reinhard's operator.
	Light = 3,
}

/// The `TextureSource` struct is one image level a thumbnail samples: its upload format and size, and where its texels
/// sit in the request's input bytes.
#[derive(Clone, Debug)]
pub(crate) struct TextureSource {
	pub(crate) format: ghi::Formats,
	pub(crate) extent: [u32; 2],
	pub(crate) bytes: Range<usize>,
	pub(crate) mode: TextureMode,
	/// Bit 0: a normal map's channels are already signed. Bit 1: one channel, shown as gray.
	pub(crate) flags: u32,
}

/// The `MeshDraw` struct is one primitive of a mesh thumbnail: a range of the packed index stream, and where its
/// vertices start in the packed vertex stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshDraw {
	pub(crate) index_count: u32,
	pub(crate) first_index: u32,
	pub(crate) vertex_offset: i32,
}

/// The `ThumbnailRequest` enum is what one thumbnail draws, with byte ranges into the input that comes with it.
#[derive(Debug)]
pub(crate) enum ThumbnailRequest {
	/// An image level.
	Texture(TextureSource),
	/// A material on a sphere: its kernel source and, in slot order, the image levels it samples.
	Material { source: String, textures: Vec<TextureSource> },
	/// A mesh: its packed vertices (position and normal, six floats each) then its 16-bit indices, and the camera.
	Mesh {
		vertices: Range<usize>,
		indices: Range<usize>,
		draws: Vec<MeshDraw>,
		camera: MeshCamera,
	},
}

/// The `ThumbnailRenderer` struct lets the thumbnail asset handler draw thumbnails on a GPU worker that it starts on
/// the first thumbnail, so bakes that draw none never create a device.
#[derive(Default)]
pub(crate) struct ThumbnailRenderer {
	worker: utils::sync::Mutex<WorkerState>,
}

/// Whether the renderer's GPU worker has started, and whether it could.
#[derive(Default)]
enum WorkerState {
	#[default]
	Uninitialized,
	Ready(GpuWorker<gpu::GPUThumbnailProcessor>),
	/// Setting the GPU up failed, with this message; every thumbnail reports it.
	Unavailable(String),
}

impl ThumbnailRenderer {
	/// Draws `request` from the bytes of `input` and returns the thumbnail's pixels: [`THUMBNAIL_RGBA_BYTES`] of sRGB RGBA8.
	pub(crate) async fn render(&self, request: ThumbnailRequest, input: Vec<u8>) -> Result<Vec<u8>, ThumbnailError> {
		let sender = {
			let mut state = self.worker.lock();
			if matches!(*state, WorkerState::Uninitialized) {
				*state = match GpuWorker::spawn("GPU Thumbnail Worker", gpu::GPUThumbnailProcessor::try_new) {
					Ok(worker) => WorkerState::Ready(worker),
					Err(error) => WorkerState::Unavailable(error.to_string()),
				};
			}
			match &*state {
				WorkerState::Ready(worker) => worker.sender(),
				WorkerState::Unavailable(message) => return Err(ThumbnailError(message.clone())),
				WorkerState::Uninitialized => unreachable!("The state was initialized above."),
			}
		};
		let pixels = sender
			.submit(request, input)
			.await
			.map_err(|_| ThumbnailError::from(GpuWorkerError::Unavailable))??;
		debug_assert_eq!(pixels.len(), THUMBNAIL_RGBA_BYTES);
		Ok(pixels)
	}
}

/// Appends to `input` the level of `image` a thumbnail samples, from the image's stored `payload`, and returns where
/// it lies and how to show it.
///
/// The level is the smallest whose longer side is at least [`THUMBNAIL_EXTENT`], or the base level when none is. Its
/// first layer is uploaded; three-channel levels gain an opaque alpha, since GPUs don't sample three-channel texels.
pub(crate) fn append_texture(
	image: &Image,
	streams: &[StreamDescription],
	payload: &[u8],
	input: &mut Vec<u8>,
) -> Result<TextureSource, String> {
	let extent_of = |level: u32| [(image.extent[0] >> level).max(1), (image.extent[1].max(1) >> level).max(1)];
	let level = (0..image.mip_count.max(1))
		.rev()
		.find(|&level| {
			let [width, height] = extent_of(level);
			width.max(height) >= THUMBNAIL_EXTENT
		})
		.unwrap_or(0);
	let extent = extent_of(level);
	let name = format!("mip[{level}]");
	let stream = streams.iter().find(|stream| stream.name() == name).ok_or_else(|| {
		format!("The image has no '{name}' stream. The most likely cause is an image baked by another engine version.")
	})?;

	// Every layer of the level follows the first one, which is the only one shown.
	let utils_extent = utils::Extent::rectangle(extent[0], extent[1]);
	let stored_format = image.format.ghi();
	let (uploaded_format, expand_from) = match (image.format, image.gamma) {
		(Formats::RGB8, Gamma::SRGB) => (ghi::Formats::RGBA8sRGB, Some(3)),
		(Formats::RGB8, Gamma::Linear) => (ghi::Formats::RGBA8UNORM, Some(3)),
		(Formats::RGB16, _) => (ghi::Formats::RGBA16UNORM, Some(6)),
		(Formats::RGBA8, Gamma::SRGB) => (ghi::Formats::RGBA8sRGB, None),
		(Formats::BC7, Gamma::SRGB) => (ghi::Formats::BC7SRGB, None),
		_ => (stored_format, None),
	};
	let stored_layer_size = ghi::ImageCopyLayout::new(stored_format, utils_extent, 1)
		.ok_or_else(|| "The image level is too large to copy. The most likely cause is corrupt image metadata.".to_string())?
		.compact_bytes_per_image;
	let stored = payload
		.get(stream.offset()..stream.offset() + stored_layer_size.min(stream.size()))
		.filter(|bytes| bytes.len() == stored_layer_size)
		.ok_or_else(|| {
			format!(
				"The image's '{name}' stream is shorter than its first layer. The most likely cause is a truncated payload."
			)
		})?;

	let start = input.len();
	match expand_from {
		// Each texel gains an opaque alpha of the channel's width.
		Some(texel_size) => {
			let channel_size = texel_size / 3;
			for texel in stored.chunks_exact(texel_size) {
				input.extend_from_slice(texel);
				input.extend(std::iter::repeat_n(0xFF, channel_size));
			}
		}
		None => input.extend_from_slice(stored),
	}

	let (mode, flags) = match image.format {
		Formats::R16F => (TextureMode::Light, 2),
		Formats::RGBA16F => (TextureMode::Light, 0),
		Formats::RG8 | Formats::RG16 | Formats::BC5 => (TextureMode::NormalMap, 0),
		Formats::BC5SNORM => (TextureMode::NormalMap, 1),
		_ if matches!(uploaded_format, ghi::Formats::RGBA8sRGB | ghi::Formats::BC7SRGB) => (TextureMode::EncodeColor, 0),
		_ => (TextureMode::AsStored, 0),
	};
	Ok(TextureSource {
		format: uploaded_format,
		extent,
		bytes: start..input.len(),
		mode,
		flags,
	})
}

/// The most triangles one flat draw holds, whose corners 16-bit indices can still count.
const FLAT_DRAW_TRIANGLES: usize = (u16::MAX as usize + 1) / 3;

/// Appends to `input` every primitive of `mesh` at full detail, from the mesh's stored `payload`: first the vertices,
/// as a position and a normal of three floats each, then the triangles' 16-bit indices. Returns the ranges of both and
/// the draws that cover every primitive.
///
/// A primitive without normals is drawn flat: each triangle gets vertices of its own, with the triangle's normal.
pub(crate) fn append_mesh(
	mesh: &Mesh,
	payload: &[u8],
	input: &mut Vec<u8>,
) -> Result<(Range<usize>, Range<usize>, Vec<MeshDraw>), String> {
	const TRUNCATED: &str =
		"The mesh's streams don't hold what it describes. The most likely cause is a truncated payload. Bake the mesh again.";
	let push = |input: &mut Vec<u8>, position: [f32; 3], normal: [f32; 3]| {
		input.extend_from_slice(
			[position, normal]
				.map(|vector| vector.map(f32::to_le_bytes))
				.as_flattened()
				.as_flattened(),
		);
	};

	let vertices_start = input.len();
	// How many vertices each primitive appended, and whether it's drawn flat.
	let mut appended = Vec::with_capacity(mesh.primitives.len());
	for primitive in mesh.primitives() {
		// Each level's streams hold the vertices it adds to the coarser levels, which come first in the primitive's order.
		let levels = || (0..primitive.lods.len() as u8).rev();
		let positions = levels()
			.filter_map(|level| mesh.positions(primitive, payload, level))
			.flatten();
		let flat = !levels().any(|level| primitive.stream(Streams::Vertices(VertexSemantics::Normal), level).is_some());
		let start = input.len();
		if flat {
			let positions = positions.collect::<Vec<_>>();
			let mut complete = positions.len() == primitive.vertex_count as usize;
			mesh.visit_triangles(primitive, payload, 0, |triangle| {
				let corners = triangle.map(|vertex| positions.get(usize::from(vertex)).copied());
				let [Some(a), Some(b), Some(c)] = corners else {
					complete = false;
					return;
				};
				let edge = |to: [f32; 3]| std::array::from_fn(|axis| to[axis] - a[axis]);
				// The shader turns the normal toward the viewer, so its sign doesn't matter.
				let normal = normalize(cross(edge(b), edge(c)));
				for corner in [a, b, c] {
					push(input, corner, normal);
				}
			})
			.filter(|_| complete)
			.ok_or(TRUNCATED)?;
		} else {
			let mut normals = levels().filter_map(|level| mesh.normals(primitive, payload, level)).flatten();
			let mut count = 0;
			for position in positions {
				push(input, position, normals.next().ok_or(TRUNCATED)?);
				count += 1;
			}
			if count != primitive.vertex_count as usize {
				return Err(TRUNCATED.to_string());
			}
		}
		appended.push(((input.len() - start) / 24, flat));
	}
	let vertices = vertices_start..input.len();

	let indices_start = input.len();
	let mut draws = Vec::with_capacity(appended.len());
	let mut vertex_offset = 0;
	for (primitive, (vertex_count, flat)) in mesh.primitives().zip(appended) {
		let mut first = input.len();
		let mut draw = |input: &[u8], vertex_offset: usize| {
			draws.push(MeshDraw {
				index_count: ((input.len() - first) / 2) as u32,
				first_index: ((first - indices_start) / 2) as u32,
				vertex_offset: vertex_offset as i32,
			});
			first = input.len();
		};
		if flat {
			for start in (0..vertex_count).step_by(FLAT_DRAW_TRIANGLES * 3) {
				let count = (vertex_count - start).min(FLAT_DRAW_TRIANGLES * 3);
				input.extend((0..count).flat_map(|index| (index as u16).to_le_bytes()));
				draw(input, vertex_offset + start);
			}
		} else {
			mesh.visit_triangles(primitive, payload, 0, |triangle| {
				input.extend_from_slice(triangle.map(u16::to_le_bytes).as_flattened());
			})
			.ok_or(TRUNCATED)?;
			draw(input, vertex_offset);
		}
		vertex_offset += vertex_count;
	}
	Ok((vertices, indices_start..input.len(), draws))
}

/// The `MeshCamera` struct is how a mesh thumbnail looks at its mesh, as the vertex shader reads it: the transform from
/// model space to clip space, and the rotation from model space to view space for normals.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct MeshCamera {
	/// Column-major.
	pub(crate) view_projection: [f32; 16],
	/// The view space's right, up, and backward axes in model space, one per row, padded to four floats.
	pub(crate) rotation: [[f32; 4]; 3],
}

/// The heading of a mesh thumbnail's camera: a turn about +Y from +Z toward +X, then a tilt above the horizon, in
/// radians. It is the editor preview's view, `VIEW` in `byte_engine::editor::views::preview`.
const MESH_VIEW: [f32; 2] = [std::f32::consts::PI + 0.6, -0.35];

/// Returns the orthographic camera that frames the box from `minimum` to `maximum` from [`MESH_VIEW`]: the sphere around
/// the box spans 120 of the thumbnail's pixels, centered, and reverse-Z depth runs from 1 at its near side to 0 at its
/// far side.
pub(crate) fn mesh_camera(minimum: [f32; 3], maximum: [f32; 3]) -> MeshCamera {
	let [yaw, pitch] = MESH_VIEW;
	let forward = [pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()];
	let right = normalize(cross(forward, [0.0, 1.0, 0.0]));
	let up = cross(right, forward);
	let backward = forward.map(|component| -component);

	let center = [0, 1, 2].map(|axis| (minimum[axis] + maximum[axis]) * 0.5);
	let half_diagonal = [0, 1, 2].map(|axis| (maximum[axis] - minimum[axis]) * 0.5);
	let radius = dot(half_diagonal, half_diagonal).sqrt().max(1.0e-6);
	let scale = (120.0 / THUMBNAIL_EXTENT as f32) / radius;

	// Each clip coordinate is an affine function of the model position: its row of weights and its offset.
	let rows = [
		(right.map(|component| component * scale), -scale * dot(right, center)),
		(up.map(|component| component * scale), -scale * dot(up, center)),
		(
			backward.map(|component| component * 0.5 / radius),
			0.5 - 0.5 * dot(backward, center) / radius,
		),
	];
	let mut view_projection = [0.0; 16];
	for (row, (weights, offset)) in rows.iter().enumerate() {
		for column in 0..3 {
			view_projection[column * 4 + row] = weights[column];
		}
		view_projection[12 + row] = *offset;
	}
	view_projection[15] = 1.0;

	let pad = |axis: [f32; 3]| [axis[0], axis[1], axis[2], 0.0];
	MeshCamera {
		view_projection,
		rotation: [pad(right), pad(up), pad(backward)],
	}
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	]
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
	let length = dot(a, a).sqrt();
	a.map(|component| component / length)
}

/// Fills every pixel of `pixels` that nothing covered, whose alpha is zero, with the thumbnail checkerboard: 16-pixel
/// squares, the top-left one sRGB gray 0.3 and the others alternating with 0.2.
pub(crate) fn fill_background(pixels: &mut [u8]) {
	const SQUARE: usize = 16;
	// sRGB 0.3 and 0.2 as bytes, rounded.
	const GRAYS: [u8; 2] = [77, 51];
	let extent = THUMBNAIL_EXTENT as usize;
	for (index, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
		if pixel[3] != 0 {
			continue;
		}
		let (x, y) = (index % extent, index / extent);
		let gray = GRAYS[(x / SQUARE + y / SQUARE) & 1];
		pixel.copy_from_slice(&[gray, gray, gray, 0xFF]);
	}
}

/// Returns whether this machine has a GPU thumbnails can draw on, for tests that skip without one.
#[cfg(test)]
pub(crate) fn gpu_available() -> bool {
	gpu::GPUThumbnailProcessor::try_new().is_ok()
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Applies the camera to a model-space point and returns its clip coordinates.
	fn project(camera: &MeshCamera, point: [f32; 3]) -> [f32; 3] {
		let m = &camera.view_projection;
		[0, 1, 2].map(|row| m[row] * point[0] + m[4 + row] * point[1] + m[8 + row] * point[2] + m[12 + row])
	}

	#[test]
	fn a_mesh_with_coarser_levels_draws_every_full_detail_triangle_from_its_own_vertices() {
		let (mesh, payload, triangles) = crate::processing::processors::mesh::tests::detailed_mesh();
		let mut input = Vec::new();
		let (vertices, indices, draws) = append_mesh(&mesh, &payload, &mut input).unwrap();

		let primitive = &mesh.primitives[0];
		assert_eq!(
			vertices.len(),
			primitive.vertex_count as usize * 24,
			"a position and a normal per vertex"
		);
		assert_eq!(draws.len(), 1);
		assert_eq!((draws[0].index_count as usize, indices.len()), (triangles * 3, triangles * 6));
		let mut used = vec![false; primitive.vertex_count as usize];
		for index in input[indices].as_chunks::<2>().0 {
			used[u16::from_le_bytes(*index) as usize] = true;
		}
		assert!(used.iter().all(|used| *used), "the grid's triangles use every vertex");
	}

	#[test]
	fn a_mesh_without_normals_draws_each_triangle_flat() {
		let (mesh, payload, triangles) = crate::processing::processors::mesh::tests::mesh_without_normals();
		let mut input = Vec::new();
		let (vertices, indices, draws) = append_mesh(&mesh, &payload, &mut input).unwrap();

		assert!(triangles > FLAT_DRAW_TRIANGLES, "the mesh should need more than one draw");
		assert_eq!(
			draws.iter().map(|draw| draw.index_count as usize).sum::<usize>(),
			triangles * 3
		);
		let vertices: &[[[f32; 3]; 2]] = &bytemuck::pod_collect_to_vec(&input[vertices]);
		let indices: &[u16] = &bytemuck::pod_collect_to_vec(&input[indices]);
		for draw in &draws {
			for triangle in indices[draw.first_index as usize..][..draw.index_count as usize]
				.as_chunks::<3>()
				.0
			{
				let [[a, normal], [b, _], [c, _]] =
					triangle.map(|index| vertices[draw.vertex_offset as usize + usize::from(index)]);
				for to in [b, c] {
					let along = dot(normal, std::array::from_fn(|axis| to[axis] - a[axis]));
					assert!(along.abs() < 1.0e-5, "the normal should be square to the triangle");
				}
			}
		}
	}

	#[test]
	fn the_mesh_camera_frames_the_bounding_sphere() {
		let camera = mesh_camera([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0]);
		let center = project(&camera, [0.0, 1.0, 0.0]);
		assert!(center[0].abs() < 1.0e-5 && center[1].abs() < 1.0e-5);
		assert!((center[2] - 0.5).abs() < 1.0e-5);

		// Every corner of the box stays inside the drawn sphere and the depth range.
		let limit = 120.0 / 128.0 + 1.0e-5;
		for corner in 0..8 {
			let point = [0, 1, 2].map(|axis| {
				if corner & (1 << axis) != 0 {
					[1.0, 2.0, 1.0][axis]
				} else {
					[-1.0, 0.0, -1.0][axis]
				}
			});
			let [x, y, z] = project(&camera, point);
			assert!(x.abs() <= limit && y.abs() <= limit, "corner {point:?} lands at {x}, {y}");
			assert!((-1.0e-5..=1.0 + 1.0e-5).contains(&z), "corner {point:?} has depth {z}");
		}

		// The camera looks down at the box, so its top is nearer than its bottom.
		assert!(project(&camera, [0.0, 2.0, 0.0])[2] > project(&camera, [0.0, 0.0, 0.0])[2]);
	}

	#[test]
	fn uncovered_pixels_take_the_checkerboard() {
		let mut pixels = vec![0; THUMBNAIL_RGBA_BYTES];
		// A covered pixel keeps its color.
		pixels[4..8].copy_from_slice(&[200, 100, 50, 255]);
		fill_background(&mut pixels);
		assert_eq!(&pixels[0..4], &[77, 77, 77, 255]);
		assert_eq!(&pixels[4..8], &[200, 100, 50, 255]);
		assert_eq!(&pixels[16 * 4..16 * 4 + 4], &[51, 51, 51, 255]);
	}

	#[test]
	fn a_large_image_uploads_its_first_level_of_at_least_128_pixels() {
		// RGBA8 sRGB, 512 by 256, with three levels: 512x256, 256x128, 128x64.
		let image = Image {
			format: Formats::RGBA8,
			gamma: Gamma::SRGB,
			extent: [512, 256, 0],
			array_layers: 1,
			mip_count: 3,
			cpu_readable: false,
			ibl: None,
			photometry: None,
		};
		let sizes = [512 * 256 * 4, 256 * 128 * 4, 128 * 64 * 4];
		let mut offset = 0;
		let streams: Vec<_> = sizes
			.iter()
			.enumerate()
			.map(|(level, &size)| {
				let stream = StreamDescription::new(format!("mip[{level}]"), size, offset);
				offset += size;
				stream
			})
			.collect();
		let payload: Vec<u8> = (0..offset).map(|index| (index % 251) as u8).collect();

		let mut input = vec![9];
		let source = append_texture(&image, &streams, &payload, &mut input).expect("The image should upload.");
		// 128x64 is the smallest level with a side of at least 128.
		assert_eq!(source.extent, [128, 64]);
		assert_eq!(source.bytes, 1..1 + sizes[2]);
		assert_eq!(source.format, ghi::Formats::RGBA8sRGB);
		assert_eq!(source.mode, TextureMode::EncodeColor);
		assert_eq!(&input[1..], &payload[sizes[0] + sizes[1]..]);
	}

	#[test]
	fn three_channel_texels_gain_an_opaque_alpha() {
		let image = Image {
			format: Formats::RGB8,
			gamma: Gamma::Linear,
			extent: [2, 1, 0],
			array_layers: 1,
			mip_count: 1,
			cpu_readable: false,
			ibl: None,
			photometry: None,
		};
		let streams = [StreamDescription::new("mip[0]", 6, 0)];
		let mut input = Vec::new();
		let source = append_texture(&image, &streams, &[1, 2, 3, 4, 5, 6], &mut input).expect("The image should upload.");
		assert_eq!(input, [1, 2, 3, 255, 4, 5, 6, 255]);
		assert_eq!(source.format, ghi::Formats::RGBA8UNORM);
		assert_eq!(source.mode, TextureMode::AsStored);
	}
}
