//! The icons the editor draws, by the purpose each one serves, so a game can swap any of them for its own.
//!
//! Give [`crate::editor::install`] a list of [`Vector`] images named by the constants in this module. Each name is a place in
//! the editor, not a picture: [`DELETE_ENTITY`] is the button that deletes the selected entity, whatever it shows. Two
//! places that share a picture today still take one icon each, so a game can tell them apart later.

use crate::editor::kit::theme::{ACCENT, ERROR, INFO, WARNING, hex, vertical};
use crate::ui::{CurvePoint, CurveSegment, FillRule, LinearGradient, Vector, VectorLayer};
use crate::utils::RGBA;

/// The `Icons` type names the icons the editor draws, as pairs of a purpose from this module and the SVG asset ID to
/// load for it on the loading thread. Pass it to [`crate::editor::install`]; a purpose left out keeps the editor's own
/// icon.
pub type Icons<'a> = &'a [(&'static str, &'static str)];

/// The button in the scene panel that deletes the selected entity.
pub const DELETE_ENTITY: &str = "delete-entity";
/// The button in the entity drawer that locks or unlocks the selected entity against viewport selection and transforms.
pub const LOCK_ENTITY: &str = "lock-entity";
/// The button on the Scale row that locks uniform scaling across X, Y, and Z.
pub const LOCK_SCALE: &str = "lock-scale";
/// The key beside an asset that something uses, which opens the asset in a window of its own.
pub const OPEN_WINDOW: &str = "open-window";
/// The button that dismisses a toast.
pub const CLOSE_TOAST: &str = "close-toast";
/// The button on a graph node that removes the node.
pub const REMOVE_NODE: &str = "remove-node";
/// The button that clears the search of the scene or of a mesh's window.
pub const CLEAR_SEARCH: &str = "clear-search";
/// The badge of a toast that says that what the user asked for is done.
pub const TOAST_DONE: &str = "toast-done";
/// The badge of a toast that reports a note.
pub const TOAST_NOTE: &str = "toast-note";
/// The badge of a toast that reports a warning.
pub const TOAST_WARNING: &str = "toast-warning";
/// The badge of a toast that reports an error.
pub const TOAST_ERROR: &str = "toast-error";
/// The mark on the scene list's row of an entity that's no camera, light, or mesh.
pub const ENTITY: &str = "entity";
/// The mark on a camera's row in the scene list.
pub const CAMERA_ENTITY: &str = "camera-entity";
/// The mark on a light's row in the scene list.
pub const LIGHT_ENTITY: &str = "light-entity";
/// The mark on the scene list's row of an entity that draws a mesh, and on a primitive's row in a mesh's window.
pub const MESH_ENTITY: &str = "mesh-entity";
/// The mark on the scene list's row of an entity that projects a decal.
pub const DECAL_ENTITY: &str = "decal-entity";
/// The mark in the search field of the scene list and of a mesh's window.
pub const SEARCH_SCENE: &str = "search-scene";
/// The palette entry that places a mesh.
pub const PLACE_MESH: &str = "place-mesh";
/// The palette entry that places a prefab.
pub const PLACE_PREFAB: &str = "place-prefab";
/// The palette entry that places a decal.
pub const PLACE_DECAL: &str = "place-decal";
/// The palette entry that places a point light, which shines every way from one point.
pub const PLACE_POINT_LIGHT: &str = "place-point-light";
/// The palette entry that places a cone light, which shines one way in a cone.
pub const PLACE_CONE_LIGHT: &str = "place-cone-light";
/// The palette entry that places a directional light, which shines one way everywhere, as the sun does.
pub const PLACE_DIRECTIONAL_LIGHT: &str = "place-directional-light";
/// The palette entry that opens a material graph.
pub const OPEN_GRAPH: &str = "open-graph";
/// The palette entry that previews a texture.
pub const PREVIEW_TEXTURE: &str = "preview-texture";
/// The palette entry that previews a stored mesh.
pub const PREVIEW_MESH: &str = "preview-mesh";
/// The palette entry that opens a material variant.
pub const OPEN_VARIANT: &str = "open-variant";
/// The palette entry that adds a node to the open graph.
pub const ADD_NODE: &str = "add-node";
/// The palette entry that shows a runtime setting.
pub const OPEN_SETTING: &str = "open-setting";
/// The palette entry that opens the main screen.
pub const MAIN_SCREEN: &str = "main-screen";
/// The palette entry that picks a file to add to the project.
pub const IMPORT_ASSET: &str = "import-asset";
/// The palette entry that starts a new level.
pub const NEW_LEVEL: &str = "new-level";
/// The palette entry that lists the levels to open.
pub const OPEN_LEVELS: &str = "open-levels";
/// The palette entry that opens a level in place of the scene's.
pub const OPEN_LEVEL: &str = "open-level";
/// The palette entry that starts a new material.
pub const NEW_MATERIAL: &str = "new-material";
/// The palette entry that starts a new material variant.
pub const NEW_VARIANT: &str = "new-variant";
/// The palette entry that picks the root material a new variant specializes.
pub const PICK_ROOT_MATERIAL: &str = "pick-root-material";
/// The palette entry that picks the folder what's being created goes in.
pub const PICK_FOLDER: &str = "pick-folder";
/// The palette entry that replaces the files of a model that was dropped again.
pub const REPLACE_MODEL: &str = "replace-model";
/// The palette entry that lists the levels to browse as a gym.
pub const BROWSE_GYMS: &str = "browse-gyms";
/// The palette entry that opens a level as a gym.
pub const OPEN_GYM: &str = "open-gym";
/// The palette entry that moves the camera to a waypoint.
pub const GO_TO_WAYPOINT: &str = "go-to-waypoint";
/// The palette entries that save a waypoint or a camera where the camera stands.
pub const SAVE_WAYPOINT: &str = "save-waypoint";
/// The palette entry that lists the scene's entities to find one, whose rows show the marks of the scene list.
pub const FIND_ENTITY: &str = "find-entity";
/// The palette entry that moves the camera to the selected entity.
pub const FOCUS_ENTITY: &str = "focus-entity";
/// The palette's entries that give an asset another name.
pub const RENAME_ASSET: &str = "rename-asset";
/// The palette's row that goes back to the page before.
pub const PAGE_BACK: &str = "page-back";

/// Every purpose the editor draws an icon for.
pub const PURPOSES: [&str; 47] = [
	DELETE_ENTITY,
	LOCK_ENTITY,
	LOCK_SCALE,
	OPEN_WINDOW,
	CLOSE_TOAST,
	REMOVE_NODE,
	CLEAR_SEARCH,
	TOAST_DONE,
	TOAST_NOTE,
	TOAST_WARNING,
	TOAST_ERROR,
	ENTITY,
	CAMERA_ENTITY,
	LIGHT_ENTITY,
	MESH_ENTITY,
	DECAL_ENTITY,
	SEARCH_SCENE,
	PLACE_MESH,
	PLACE_PREFAB,
	PLACE_DECAL,
	PLACE_POINT_LIGHT,
	PLACE_CONE_LIGHT,
	PLACE_DIRECTIONAL_LIGHT,
	OPEN_GRAPH,
	PREVIEW_TEXTURE,
	PREVIEW_MESH,
	OPEN_VARIANT,
	ADD_NODE,
	OPEN_SETTING,
	MAIN_SCREEN,
	IMPORT_ASSET,
	NEW_LEVEL,
	OPEN_LEVELS,
	OPEN_LEVEL,
	NEW_MATERIAL,
	NEW_VARIANT,
	PICK_ROOT_MATERIAL,
	PICK_FOLDER,
	REPLACE_MODEL,
	BROWSE_GYMS,
	OPEN_GYM,
	GO_TO_WAYPOINT,
	SAVE_WAYPOINT,
	FIND_ENTITY,
	FOCUS_ENTITY,
	RENAME_ASSET,
	PAGE_BACK,
];

/// Warns about any icon override whose name is not one of [`PURPOSES`].
pub(crate) fn warn_unknown(icons: Icons<'_>) {
	for (name, _) in icons {
		if !PURPOSES.contains(name) {
			log::warn!(
				"The editor doesn't draw an icon named \"{name}\". The name is likely misspelled or names a picture instead of a place. Name it by one of the purposes in byte_engine::editor::views::icons, such as DELETE_ENTITY."
			);
		}
	}
}

/// The editor's own icon for every purpose, which it draws until the game's icon for the same one loads.
pub(crate) fn defaults() -> Box<[(&'static str, Vector)]> {
	PURPOSES.map(|purpose| (purpose, own(purpose))).into()
}

/// The icon for `purpose` among `icons`, which hold one for each of [`PURPOSES`].
pub(crate) fn find<'a>(icons: &'a [(&'static str, Vector)], purpose: &str) -> &'a Vector {
	icons
		.iter()
		.find(|(name, _)| *name == purpose)
		.map(|(_, icon)| icon)
		.expect("The editor holds an icon for every purpose.")
}

/// The editor's own icon for `purpose`.
///
/// The icons are drawn in a 24 by 24 box in a frosted glass style: a solid shape at the back, and a translucent one
/// with a lit rim in front, which blurs the part of the back shape it covers. A back shape without a paint takes the
/// place's color, such as a lighter one under the pointer, and the glass picks that color up.
pub(crate) fn own(purpose: &str) -> Vector {
	match purpose {
		DELETE_ENTITY | REMOVE_NODE => trash_can(),
		LOCK_ENTITY => padlock(),
		LOCK_SCALE => chain(),
		OPEN_WINDOW => leaving_arrow(),
		CLOSE_TOAST | CLEAR_SEARCH => cross(),
		PAGE_BACK => chevron(),
		TOAST_DONE => badge(
			&rectangle([1.0, 1.0, 23.0, 23.0], 11.0),
			// A check mark. The radius of its inner corner cancels the copy's growth there, which keeps it sharp.
			&[&[
				Corner(6.82, 10.38, 1.3),
				Corner(10.4, 13.96, -0.75),
				Corner(17.38, 6.98, 1.3),
				Corner(19.22, 8.82, 1.3),
				Corner(10.4, 17.64, 1.3),
				Corner(4.98, 12.22, 1.3),
			]],
			ACCENT,
		),
		TOAST_NOTE => badge(
			&rectangle([1.0, 1.0, 23.0, 23.0], 11.0),
			&[&pill([10.5, 5.2, 13.5, 8.2]), &pill([10.7, 10.2, 13.3, 18.6])],
			INFO,
		),
		TOAST_WARNING => badge(
			&[Corner(12.0, -1.6, 3.2), Corner(25.2, 21.5, 3.2), Corner(-1.2, 21.5, 3.2)],
			&[&pill([10.7, 6.8, 13.3, 14.2]), &pill([10.5, 15.8, 13.5, 18.8])],
			WARNING,
		),
		TOAST_ERROR => badge(
			&[
				Corner(7.44, 1.0, 7.0),
				Corner(16.56, 1.0, 7.0),
				Corner(23.0, 7.44, 7.0),
				Corner(23.0, 16.56, 7.0),
				Corner(16.56, 23.0, 7.0),
				Corner(7.44, 23.0, 7.0),
				Corner(1.0, 16.56, 7.0),
				Corner(1.0, 7.44, 7.0),
			],
			&[&pill([10.7, 5.4, 13.3, 13.6]), &pill([10.5, 15.6, 13.5, 18.6])],
			ERROR,
		),
		CAMERA_ENTITY => camera(),
		LIGHT_ENTITY => bulb(),
		MESH_ENTITY => cube(),
		DECAL_ENTITY | PLACE_DECAL => stamp(),
		SEARCH_SCENE => magnifier(),
		_ => tiles(),
	}
}

/// A padlock: a shackle in the place's color behind a glass body.
fn padlock() -> Vector {
	let mut shackle = Vec::new();
	outline(&mut shackle, &rectangle([6.5, 2.0, 17.5, 13.0], 5.5), 0.0);
	outline(&mut shackle, &rectangle([9.0, 4.5, 15.0, 13.0], 3.0), 0.0);
	let body = rectangle([4.0, 10.5, 20.0, 22.0], 3.0);
	picture(VectorLayer::plain(shackle, FillRule::EvenOdd), glass(&body, &[], CLEAR))
}

/// A chain: a link in the place's color, and a glass one through its end, both along the rising diagonal.
fn chain() -> Vector {
	const THICKNESS: f32 = 2.8;
	// A link's outer and inner edge, its middle `along` the diagonal from the icon's.
	let link = |along: f32| {
		let edges = [12.0 + along - 7.5, 7.5, 12.0 + along + 7.5, 16.5];
		let hole = [
			edges[0] + THICKNESS,
			edges[1] + THICKNESS,
			edges[2] - THICKNESS,
			edges[3] - THICKNESS,
		];
		[edges, hole].map(|edges| {
			pill(edges).map(|Corner(x, y, radius)| {
				let (x, y) = (
					(x - 12.0) * std::f32::consts::FRAC_1_SQRT_2,
					(y - 12.0) * std::f32::consts::FRAC_1_SQRT_2,
				);
				Corner(12.0 + x + y, 12.0 - x + y, radius)
			})
		})
	};
	let [edge, hole] = link(-4.5);
	let mut back = Vec::new();
	outline(&mut back, &edge, 0.0);
	outline(&mut back, &hole, 0.0);
	let [edge, hole] = link(4.5);
	picture(VectorLayer::plain(back, FillRule::EvenOdd), glass(&edge, &[&hole], CLEAR))
}

/// An arrow in the place's color that leaves a glass window through its top right corner.
fn leaving_arrow() -> Vector {
	const HALF: f32 = 1.4;
	const RADIUS: f32 = HALF * std::f32::consts::SQRT_2;
	let mut arrow = Vec::new();
	outline(&mut arrow, &pill([11.5, 1.5, 22.5, 4.3]), 0.0);
	outline(&mut arrow, &pill([19.7, 1.5, 22.5, 12.5]), 0.0);
	let (low, high) = (10.0, 20.5);
	let shaft = [
		Corner(high - HALF, 24.0 - high - HALF, RADIUS),
		Corner(high + HALF, 24.0 - high + HALF, RADIUS),
		Corner(low + HALF, 24.0 - low + HALF, RADIUS),
		Corner(low - HALF, 24.0 - low - HALF, RADIUS),
	];
	outline(&mut arrow, &shaft, 0.0);
	let window = rectangle([1.5, 7.0, 17.0, 22.5], 4.0);
	picture(VectorLayer::plain(arrow, FillRule::NonZero), glass(&window, &[], CLEAR))
}

/// A stamp: a handle in the place's color behind a rounded glass base pad.
fn stamp() -> Vector {
	let mut handle = Vec::new();
	outline(&mut handle, &rectangle([8.5, 2.0, 15.5, 9.0], 3.5), 0.0);
	outline(&mut handle, &rectangle([10.0, 7.0, 14.0, 15.0], 1.5), 0.0);
	let base = rectangle([3.0, 13.5, 21.0, 21.5], 3.0);
	picture(VectorLayer::plain(handle, FillRule::NonZero), glass(&base, &[], CLEAR))
}

/// A trash can: a lid with a handle, in the place's color, behind a glass can with two slats cut out of it.
fn trash_can() -> Vector {
	let mut lid = Vec::new();
	outline(&mut lid, &rectangle([2.5, 4.0, 21.5, 8.5], 2.0), 0.0);
	outline(&mut lid, &rectangle([8.0, 1.0, 16.0, 7.0], 2.5), 0.0);
	let can = [
		Corner(4.5, 6.5, 1.5),
		Corner(19.5, 6.5, 1.5),
		Corner(18.4, 23.0, 3.5),
		Corner(5.6, 23.0, 3.5),
	];
	let slats: [&[Corner]; 2] = [&pill([8.7, 11.0, 10.5, 18.5]), &pill([13.5, 11.0, 15.3, 18.5])];
	picture(VectorLayer::plain(lid, FillRule::NonZero), glass(&can, &slats, CLEAR))
}

/// An ×: a bar in the place's color under a glass one.
fn cross() -> Vector {
	// Half a bar's thickness, across the bar's diagonal, and its corners' radius, which rounds its ends off.
	const HALF: f32 = 1.4;
	const RADIUS: f32 = HALF * std::f32::consts::SQRT_2;
	let (low, high) = (4.5, 19.5);
	let mut back = Vec::new();
	outline(
		&mut back,
		&[
			Corner(low + HALF, low - HALF, RADIUS),
			Corner(high + HALF, high - HALF, RADIUS),
			Corner(high - HALF, high + HALF, RADIUS),
			Corner(low - HALF, low + HALF, RADIUS),
		],
		0.0,
	);
	let front = [
		Corner(high + HALF, low + HALF, RADIUS),
		Corner(low + HALF, high + HALF, RADIUS),
		Corner(low - HALF, high - HALF, RADIUS),
		Corner(high - HALF, low - HALF, RADIUS),
	];
	picture(VectorLayer::plain(back, FillRule::NonZero), glass(&front, &[], CLEAR))
}

/// A ‹: an arm in the place's color under a glass one.
fn chevron() -> Vector {
	const HALF: f32 = 1.4;
	const RADIUS: f32 = HALF * std::f32::consts::SQRT_2;
	let (point, end) = (8.0, 15.5);
	// The arm from the point, in the middle, to its end, which lies below for a `side` of 1 and above for -1.
	let arm = |side: f32| {
		let (low, high) = (12.0, 12.0 + (end - point) * side);
		let corners = [
			Corner(point, low - 2.0 * HALF * side, RADIUS),
			Corner(end + 2.0 * HALF, high, RADIUS),
			Corner(end, high + 2.0 * HALF * side, RADIUS),
			Corner(point - 2.0 * HALF, low, RADIUS),
		];
		// Corners go around clockwise, which the mirrored arm turns around.
		if side < 0.0 {
			let [a, b, c, d] = corners;
			[d, c, b, a]
		} else {
			corners
		}
	};
	let mut back = Vec::new();
	outline(&mut back, &arm(-1.0), 0.0);
	picture(VectorLayer::plain(back, FillRule::NonZero), glass(&arm(1.0), &[], CLEAR))
}

/// A toast's badge: `shape` in glass of a `color`, with `marks` cut out of it that show a white copy of them behind.
fn badge(shape: &[Corner], marks: &[&[Corner]], color: RGBA) -> Vector {
	let mut copy = Vec::new();
	for mark in marks {
		// The copy reaches past the cuts, so the glass blurs its edge into a glow around them.
		outline(&mut copy, mark, -0.75);
	}
	let copy = VectorLayer {
		paint: Some(RGBA::white().into()),
		..VectorLayer::plain(copy, FillRule::NonZero)
	};
	let tint = [RGBA { a: 0.8, ..color }, RGBA { a: 0.6, ..color }];
	picture(copy, glass(shape, marks, tint))
}

/// Two overlapping tiles, the front one glass, for the places that tell what an entry is by its color alone.
fn tiles() -> Vector {
	let mut back = Vec::new();
	outline(&mut back, &rectangle([7.0, 1.0, 23.0, 17.0], 5.0), 0.0);
	let front = rectangle([1.0, 7.0, 17.0, 23.0], 5.0);
	picture(VectorLayer::plain(back, FillRule::NonZero), glass(&front, &[], CLEAR))
}

/// A movie camera: a lens hood, in the place's color, behind a glass body.
fn camera() -> Vector {
	let mut hood = Vec::new();
	outline(
		&mut hood,
		&[Corner(8.0, 12.0, 1.0), Corner(23.0, 4.0, 2.5), Corner(23.0, 20.0, 2.5)],
		0.0,
	);
	let body = rectangle([1.0, 5.0, 17.0, 19.0], 4.5);
	picture(VectorLayer::plain(hood, FillRule::NonZero), glass(&body, &[], CLEAR))
}

/// A light bulb: a round bulb, in the place's color, in a glass socket.
fn bulb() -> Vector {
	let mut bulb = Vec::new();
	outline(&mut bulb, &rectangle([3.5, 1.0, 20.5, 18.0], 8.5), 0.0);
	let socket = rectangle([7.0, 13.0, 17.0, 23.0], 3.5);
	picture(VectorLayer::plain(bulb, FillRule::NonZero), glass(&socket, &[], CLEAR))
}

/// A cube seen from a corner, in the place's color, with one side of glass.
fn cube() -> Vector {
	let mut cube = Vec::new();
	let hexagon = [
		Corner(12.0, 0.5, 2.0),
		Corner(22.0, 6.25, 2.0),
		Corner(22.0, 17.75, 2.0),
		Corner(12.0, 23.5, 2.0),
		Corner(2.0, 17.75, 2.0),
		Corner(2.0, 6.25, 2.0),
	];
	outline(&mut cube, &hexagon, 0.0);
	let side = [
		Corner(2.0, 6.25, 2.0),
		Corner(12.0, 12.0, 1.0),
		Corner(12.0, 23.5, 2.0),
		Corner(2.0, 17.75, 2.0),
	];
	picture(VectorLayer::plain(cube, FillRule::NonZero), glass(&side, &[], CLEAR))
}

/// A magnifier: a handle, in the place's color, behind a glass lens.
fn magnifier() -> Vector {
	// Half the handle's thickness, across its diagonal.
	const HALF: f32 = 1.4;
	const RADIUS: f32 = HALF * std::f32::consts::SQRT_2;
	let (low, high) = (12.0, 21.0);
	let mut handle = Vec::new();
	outline(
		&mut handle,
		&[
			Corner(low + HALF, low - HALF, RADIUS),
			Corner(high + HALF, high - HALF, RADIUS),
			Corner(high - HALF, high + HALF, RADIUS),
			Corner(low - HALF, low + HALF, RADIUS),
		],
		0.0,
	);
	let lens = rectangle([1.5, 1.5, 17.5, 17.5], 8.0);
	picture(VectorLayer::plain(handle, FillRule::NonZero), glass(&lens, &[], CLEAR))
}

/// The top and bottom colors of glass without a tint of its own.
const CLEAR: [RGBA; 2] = [hex(0xE3E3E5, 0.6), hex(0xBBBBC0, 0.6)];

/// A `back` shape behind a `glass` front, in the icons' box.
fn picture(back: VectorLayer, glass: [VectorLayer; 2]) -> Vector {
	let [front, rim] = glass;
	Vector::new([24.0, 24.0], vec![back, front, rim])
}

/// A pane of glass in `shape` with `cuts` through it, shaded from the first `tint` at its top to the second at its
/// bottom, which blurs what's behind it, and the rim of light around its edge, which fades out below its middle.
fn glass(shape: &[Corner], cuts: &[&[Corner]], tint: [RGBA; 2]) -> [VectorLayer; 2] {
	const RIM: f32 = 0.75;
	let mut pane = Vec::new();
	outline(&mut pane, shape, 0.0);
	// The rim is what the even-odd rule leaves between the edge and a copy of it moved inward.
	let mut rim = pane.clone();
	outline(&mut rim, shape, RIM);
	for cut in cuts {
		outline(&mut pane, cut, 0.0);
	}
	let light = LinearGradient::relative([0.0, 0.0], [0.0, 0.6], RGBA::white(), hex(0xFFFFFF, 0.0));
	[
		VectorLayer {
			segments: pane,
			fill_rule: FillRule::EvenOdd,
			paint: Some(vertical(tint[0], tint[1])),
			backdrop_blur: 2.0,
		},
		VectorLayer {
			paint: Some(light.into()),
			..VectorLayer::plain(rim, FillRule::EvenOdd)
		},
	]
}

/// A corner of a convex outline: where its two edges would meet, and the radius that rounds it.
#[derive(Clone, Copy)]
struct Corner(f32, f32, f32);

/// The corners of a rectangle with `[left, top, right, bottom]` edges, rounded by `radius`, clockwise from its top left.
fn rectangle([left, top, right, bottom]: [f32; 4], radius: f32) -> [Corner; 4] {
	[
		Corner(left, top, radius),
		Corner(right, top, radius),
		Corner(right, bottom, radius),
		Corner(left, bottom, radius),
	]
}

/// A rectangle whose shorter sides are half circles.
fn pill(edges: [f32; 4]) -> [Corner; 4] {
	let [left, top, right, bottom] = edges;
	rectangle(edges, (right - left).min(bottom - top) * 0.5)
}

/// Appends the convex outline through `corners`, clockwise, to `segments` as one closed contour, with every edge
/// moved inward by `inset`, or outward where it's negative. The radii follow, so the corners stay concentric.
fn outline(segments: &mut Vec<CurveSegment>, corners: &[Corner], inset: f32) {
	let count = corners.len();
	// The direction of the edge that leaves each corner.
	let direction = |index: usize| {
		let (Corner(x, y, _), Corner(to_x, to_y, _)) = (corners[index % count], corners[(index + 1) % count]);
		let length = (to_x - x).hypot(to_y - y);
		((to_x - x) / length, (to_y - y) / length)
	};
	// The curve around a corner, from its start on the incoming edge to its end on the outgoing one.
	let arc = |index: usize| {
		let Corner(x, y, radius) = corners[index % count];
		let (in_x, in_y) = direction(index + count - 1);
		let (out_x, out_y) = direction(index);
		let cosine = in_x * out_x + in_y * out_y;
		// Both edges move along their inward normals, which moves the corner along the normals' sum.
		let shift = inset / (1.0 + cosine);
		let (x, y) = (x - (in_y + out_y) * shift, y + (in_x + out_x) * shift);
		let radius = (radius - inset).max(0.0);
		// The tangents of a half and a quarter of the angle the outline turns by, which place the arc's ends and the
		// control points of the cubic that follows it.
		let half = (in_x * out_y - in_y * out_x) / (1.0 + cosine);
		let quarter = half / (1.0 + (1.0 + half * half).sqrt());
		let reach = radius * half;
		let control = reach - radius * quarter * 4.0 / 3.0;
		[
			CurvePoint::new(x - in_x * reach, y - in_y * reach),
			CurvePoint::new(x - in_x * control, y - in_y * control),
			CurvePoint::new(x + out_x * control, y + out_y * control),
			CurvePoint::new(x + out_x * reach, y + out_y * reach),
		]
	};
	for index in 0..count {
		let [from, control0, control1, to] = arc(index);
		segments.push(CurveSegment::Cubic {
			from,
			control0,
			control1,
			to,
		});
		segments.push(CurveSegment::Line {
			from: to,
			to: arc(index + 1)[0],
		});
	}
}
