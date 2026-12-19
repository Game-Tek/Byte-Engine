use super::{bake_sequence, bake_setup};
use crate::resources::sequence::{SetupSection, SetupSource};

fn bake(source: &str) -> Result<crate::resources::sequence::Sequence, String> {
	bake_sequence(source.as_bytes())
}

/// A sequence that uses every section, so each test can break one rule of it.
const FULL: &str = r#"{
	"$schema": "../schemas/sequence.schema.json",
	duration: 12,
	slots: ["hero", "sun", "window"],
	setups: {
		night: { "$resource": "setups/night.setup" },
		close: {
			prefab: { "$resource": "props/table.prefab" },
			transform: { position: [1, 0, 2] },
			overrides: [{ kind: "directional_light", slot: "sun", intensity: 0.5 }],
			slots: ["sun"],
		},
	},
	cameras: { wide: { fov: 50 }, tight: { fov: 30, f_number: 1.8 } },
	shots: [
		{ name: "establish", start: 0, camera: "wide", setups: ["night"] },
		{ name: "bow", start: 4, camera: "close/lens", setups: ["night", "close"] },
	],
	markers: [{ name: "late", time: 9 }, { name: "door.open", time: 4.5, required: true }],
	holds: [{ name: "await.player", time: 8 }],
	tracks: [
		{ kind: "animation", slot: "hero", sections: [{ clip: { "$resource": "hero.glb#animations/Bow" }, start: 4 }] },
		{ kind: "camera", slot: "tight", fov: { linear: [[0, 30], [4, 20]] } },
		{ kind: "point_light", slot: "close/key", intensity: { step: [[0, 1]] } },
		{ kind: "setup", sections: [{ setup: "close", start: 9, end: 12 }] },
		{ kind: "audio", sections: [{ graph: { "$resource": "sfx/bell.audiograph" }, start: 4.5 }] },
	],
}"#;

#[test]
fn a_full_sequence_bakes_with_its_names_resolved_and_its_resources_linked() {
	let sequence = bake(FULL).expect("a valid sequence should bake");

	assert_eq!(sequence.duration, 12.0);
	assert_eq!(sequence.slots, ["hero", "sun", "window"]);
	assert_eq!(
		sequence.setups.iter().map(|setup| setup.name.as_str()).collect::<Vec<_>>(),
		["night", "close"],
		"setups keep file order"
	);
	assert_eq!(
		sequence.setups[0].source,
		SetupSource::Resource(crate::Link::new("setups/night.setup"))
	);
	let SetupSource::Inline(close) = &sequence.setups[1].source else {
		panic!("an in-place setup should stay in place");
	};
	assert_eq!(close.prefab.as_deref(), Some("props/table.prefab"));
	assert_eq!(close.transform.position, [1.0, 0.0, 2.0]);
	assert_eq!(close.overrides[0].kind, "directional_light");

	assert_eq!(sequence.cameras[0].fov, 50.0);
	assert_eq!(
		sequence.cameras[0].near, 0.1,
		"unset camera fields take the engine camera's defaults"
	);
	assert_eq!(sequence.cameras[1].f_number, Some(1.8));

	assert_eq!(sequence.shots[1].setups, [0, 1], "shots name setups by index");
	assert_eq!(
		sequence.markers.iter().map(|marker| marker.name.as_str()).collect::<Vec<_>>(),
		["door.open", "late"],
		"markers are sorted by time"
	);
	assert!(sequence.markers[0].required);

	let camera = &sequence.tracks[1];
	assert_eq!(camera.kind, "camera");
	assert_eq!(camera.slot.as_deref(), Some("tight"));
	let payload: serde_json::Value = serde_json::from_str(&camera.payload).unwrap();
	assert_eq!(payload, serde_json::json!({ "fov": { "linear": [[0, 30], [4, 20]] } }));
	assert_eq!(sequence.tracks[3].kind, "audio", "`setup` tracks leave the tracks");
	assert_eq!(sequence.tracks[3].slot, None);
	assert_eq!(
		sequence.setup_sections,
		[SetupSection {
			setup: 1,
			start: 9.0,
			end: 12.0
		}],
		"`setup` track sections name setups by index"
	);

	assert_eq!(
		sequence.resources.iter().map(|link| link.id().as_str()).collect::<Vec<_>>(),
		[
			"hero.glb#animations/Bow",
			"props/table.prefab",
			"setups/night.setup",
			"sfx/bell.audiograph"
		],
		"every reference is linked once, in ID order"
	);
}

/// Bakes `FULL` with `from` replaced by `to`, and returns the error it fails with.
fn broken(from: &str, to: &str) -> String {
	assert!(FULL.contains(from), "the test's replacement should apply");
	bake(&FULL.replacen(from, to, 1)).expect_err("the broken sequence should fail")
}

#[test]
fn shots_must_start_at_zero_and_increase() {
	assert!(broken(r#"name: "establish", start: 0"#, r#"name: "establish", start: 1"#).contains("starts at 1"));
	assert!(broken(r#"name: "bow", start: 4"#, r#"name: "bow", start: 0"#).contains("shot 'bow'"));
	assert!(broken(r#"name: "bow", start: 4"#, r#"name: "bow", start: 12"#).contains("shot 'bow'"));
}

#[test]
fn shots_need_a_window_slot() {
	assert!(broken(r#"["hero", "sun", "window"]"#, r#"["hero", "sun"]"#).contains("`window` slot"));
}

#[test]
fn a_shot_camera_in_a_setup_needs_the_shot_to_activate_it() {
	let error = broken(r#"setups: ["night", "close"] }"#, r#"setups: ["night"] }"#);
	assert!(error.contains("close/lens"), "{error}");
}

#[test]
fn unknown_names_are_rejected() {
	assert!(broken(r#"camera: "wide""#, r#"camera: "far""#).contains("'far'"));
	assert!(broken(r#"setups: ["night"] }"#, r#"setups: ["day"] }"#).contains("'day'"));
	assert!(broken(r#"slot: "tight""#, r#"slot: "nobody""#).contains("'nobody'"));
	assert!(broken(r#"setup: "close", start: 9"#, r#"setup: "far", start: 9"#).contains("'far'"));
	assert!(broken(r#"slot: "close/key""#, r#"slot: "gone/key""#).contains("gone/key"));
}

#[test]
fn names_are_unique_across_slots_setups_and_cameras() {
	assert!(broken("wide: { fov: 50 }", "hero: { fov: 50 }").contains("'hero'"));
	assert!(broken(r#"["hero", "sun", "window"]"#, r#"["hero", "a/b", "window"]"#).contains("'a/b'"));
}

#[test]
fn times_stay_inside_the_duration() {
	assert!(broken("time: 9 }", "time: 13 }").contains("marker 'late'"));
	assert!(broken("time: 8 }", "time: 12 }").contains("hold 'await.player'"));
	assert!(broken("duration: 12", "duration: 0").contains("`duration`"));
}

#[test]
fn setups_must_declare_and_be_declared_slots() {
	assert!(broken(r#"slots: ["sun"],"#, "slots: [],").contains("override 0"));
	let error = bake(&FULL.replacen(r#"slots: ["hero", "sun", "window"]"#, r#"slots: ["hero", "window"]"#, 1))
		.expect_err("a setup slot the sequence doesn't declare should fail");
	assert!(error.contains("slot 'sun'"), "{error}");
}

#[test]
fn unknown_fields_are_rejected() {
	assert!(broken("duration: 12,", "duration: 12, speed: 2,").contains("speed"));
	assert!(broken("fov: 50 }", "fov: 50, zoom: 2 }").contains("zoom"));
}

#[test]
fn a_setup_file_bakes_with_its_prefab_and_parameters() {
	let setup = bake_setup(
		br#"{
			"$schema": "../schemas/setup.schema.json",
			prefab: { "$resource": "lights/night.prefab" },
			parameters: { warmth: 3200, lamp: { "$resource": "ies/lamp.ies" } },
			overrides: [{ kind: "material_parameter", slot: "glass", name: "emission", value: 2 }],
			slots: ["glass"],
		}"#,
	)
	.expect("a valid setup should bake");

	assert_eq!(setup.prefab.as_deref(), Some("lights/night.prefab"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&setup.parameters).unwrap()["warmth"],
		3200
	);
	assert_eq!(
		setup.resources.iter().map(|link| link.id().as_str()).collect::<Vec<_>>(),
		["ies/lamp.ies", "lights/night.prefab"]
	);
}

#[test]
fn a_setup_rejects_setup_overrides() {
	let error = bake_setup(br#"{ overrides: [{ kind: "setup", sections: [] }] }"#).expect_err("setup isn't an override");
	assert!(error.contains("`setup`"), "{error}");
}

#[test]
fn malformed_resource_references_are_rejected() {
	let error = broken(r#"{ "$resource": "sfx/bell.audiograph" }"#, r#"{ "$resource": 0 }"#);
	assert!(error.contains("malformed resource reference"), "{error}");
	let error = broken(
		r#"{ "$resource": "hero.glb#animations/Bow" }"#,
		r#"{ "$resource": "hero.glb#animations/Bow", loop: true }"#,
	);
	assert!(error.contains("malformed resource reference"), "{error}");
	let error = broken(r#"{ "$resource": "setups/night.setup" }"#, r#"{ "$resource": "" }"#);
	assert!(error.contains("empty ID"), "{error}");
}
