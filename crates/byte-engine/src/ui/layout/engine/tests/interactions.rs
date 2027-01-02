//! Tests of the interactions a tool asks for by element, which must do what the pointer and the keys do.

use super::*;
use crate::utils::r#async::select;
use crate::ui::{Interaction, Interactions, Scroll};

/// Reads interactions as the inspector posts them.
fn interactions(json: &[&str]) -> Interactions {
	let mut interactions = Interactions::default();
	for json in json {
		interactions.push(facet_json::from_str::<Interaction>(json).unwrap_or_else(|error| panic!("{json}: {error}")));
	}
	interactions
}

/// Plays `interactions` as a host does, until none wait and the engine rests.
fn play<C: 'static>(engine: &mut Engine<C>, mut interactions: Interactions) {
	settle_in(engine, Size::new(128, 128));
	for _ in 0..200 {
		for step in interactions.steps(engine) {
			engine.play(step);
		}
		tick_frame(engine, Size::new(128, 128), step());
		if !interactions.waiting() && engine.next_tick().is_none() {
			return;
		}
	}
	panic!("the interactions never finished");
}

#[derive(Default)]
struct Log {
	events: Vec<String>,
	items: Vec<u32>,
}

impl Log {
	fn add(&mut self, event: impl Into<String>) {
		self.events.push(event.into());
	}
}

/// A button that opens a menu over it, whose entry logs its click.
fn menu() -> Engine<Log> {
	mount(Log::default(), async move |ctx| {
		let mut button = ctx.element("open").container(|c| c.size(40.into()).hit_testable(true)).await;
		button.element("text").text("Open", |t| t).await;
		button.on(Events::Actuated).await;
		ctx.with(|log| log.add("opened")).await;
		let mut menu = ctx
			.element("menu")
			.container(|c| {
				c.absolute_position(0, 0)
					.size(100.into())
					.depth(Depth::Absolute(5))
					.hit_testable(true)
					.flow(flow::column)
			})
			.await;
		let mut rows = Vec::new();
		for index in 0..3 {
			rows.push(
				menu.element(("row", index))
					.container(|c| c.width(100.into()).height(20.into()).hit_testable(true))
					.await,
			);
		}
		rows[2].on(Events::Actuated).await;
		ctx.with(|log| log.add("third row")).await;
		std::future::pending::<()>().await;
	})
}

#[test]
fn an_interaction_finds_its_element_in_what_the_one_before_opened() {
	let mut engine = menu();
	// The button's text takes no hits, so the button that holds it does.
	let posted = interactions(&[
		r#"{ "Click": { "element": ["open", "text"] } }"#,
		r#"{ "Click": { "element": ["menu", ["row", 2]] } }"#,
	]);
	play(&mut engine, posted);
	assert_eq!(engine.ctx().events, ["opened", "third row"]);
}

#[test]
fn an_interaction_that_cannot_be_played_is_skipped_and_changes_nothing() {
	let mut engine = menu();
	let posted = interactions(&[
		r#"{ "Click": { "element": ["opne"] } }"#,
		r#"{ "Click": { "element": [] } }"#,
		r#"{ "Focus": { "element": ["open"] } }"#,
		r#"{ "Scroll": { "element": ["open"], "by": [0, 10] } }"#,
		r#"{ "Type": { "text": "a" } }"#,
		r#"{ "Drag": { "element": ["open"], "to": ["nowhere"] } }"#,
	]);
	play(&mut engine, posted);
	assert_eq!(engine.ctx().events, [""; 0]);
	assert!(engine.drag().is_none());

	// The menu covers the button now, so a click on it would land on the menu.
	let posted = interactions(&[
		r#"{ "Click": { "element": ["open"] } }"#,
		r#"{ "Click": { "element": ["open"] } }"#,
		r#"{ "Click": { "element": ["menu", ["row", 2]] } }"#,
	]);
	play(&mut engine, posted);
	assert_eq!(engine.ctx().events, ["opened", "third row"]);
}

#[test]
fn a_drag_is_seen_on_its_way_and_drops_on_the_element() {
	let mut engine = mount(Log::default(), async move |ctx| {
		let mut source = ctx
			.element("source")
			.container(|c| c.absolute_position(0, 0).size(20.into()).hit_testable(true).draggable(true))
			.await;
		let mut target = ctx
			.element("target")
			.container(|c| c.absolute_position(60, 60).size(40.into()).hit_testable(true))
			.await;
		loop {
			let event = utils::r#async::select_biased! {
				event = source.on(Events::Dragged) => format!("dragged {:?}", event.delta.map(|delta| (delta.x, delta.y)).unwrap()),
				_ = target.on(Events::Dropped) => "dropped".to_owned(),
				_ = target.on(Events::PointerEntered) => "entered".to_owned(),
			};
			ctx.with(|log| log.add(event)).await;
		}
	});
	play(
		&mut engine,
		interactions(&[r#"{ "Drag": { "element": ["source"], "to": ["target"] } }"#]),
	);
	let events = &engine.ctx().events;
	assert!(events.contains(&"dragged (70.0, 70.0)".to_owned()), "{events:?}");
	assert_eq!(events.iter().filter(|event| *event == "dropped").count(), 1, "{events:?}");

	play(&mut engine, interactions(&[r#"{ "Hover": { "element": ["source"] } }"#]));
	assert_eq!(engine.hovered(), engine.locate(["source"]));
}

#[test]
fn a_list_item_is_named_by_its_place_and_a_reveal_brings_it_into_reach() {
	let mut engine = mount(
		Log {
			items: (0..20).collect(),
			..Log::default()
		},
		async move |ctx| {
			let mut list = ctx
				.element("list")
				.container(|c| {
					c.width(100.into())
						.height(60.into())
						.clip(true)
						.scroll(Scroll::y())
						.flow(flow::column)
				})
				.await;
			list.each(
				|log: &Log| log.items.as_slice(),
				async |ctx, item: u32| {
					let mut row = ctx
						.element("row")
						.container(|c| c.width(100.into()).height(20.into()).hit_testable(true))
						.await;
					loop {
						row.on(Events::Actuated).await;
						ctx.with(move |log: &mut Log| log.add(item.to_string())).await;
					}
				},
			)
			.await;
			std::future::pending::<()>().await;
		},
	);
	let click = r#"{ "Click": { "element": ["list", { "item": 15 }, "row"] } }"#;
	play(&mut engine, interactions(&[click]));
	assert_eq!(engine.ctx().events, [""; 0], "it's scrolled out of view");

	let reveal = r#"{ "Reveal": { "element": ["list", { "item": 15 }, "row"] } }"#;
	play(&mut engine, interactions(&[reveal]));
	play(&mut engine, interactions(&[click]));
	// The place is the one the list shows now.
	engine.ctx_mut().items.reverse();
	play(&mut engine, interactions(&[reveal]));
	play(&mut engine, interactions(&[click]));
	assert_eq!(engine.ctx().events, ["15", "4"]);

	let before = engine
		.find(["list".into(), crate::ui::PathKey::Item(15), "row".into()])
		.unwrap()
		.logical
		.y();
	play(
		&mut engine,
		interactions(&[r#"{ "Scroll": { "element": ["list"], "by": [0, -20] } }"#]),
	);
	let after = engine
		.find(["list".into(), crate::ui::PathKey::Item(15), "row".into()])
		.unwrap()
		.logical
		.y();
	assert_eq!(after - before, 20.0);
}

#[test]
fn a_field_takes_typed_text_once_it_has_focus() {
	let mut engine = mount(Log::default(), async move |ctx| {
		let mut field = ctx.element("field").text_field("", |f| f).await;
		field.request_focus().await;
		loop {
			let edit = field.on_text_edit().await.edit;
			ctx.with(move |log| log.add(format!("{edit:?}"))).await;
		}
	});
	play(&mut engine, interactions(&[r#"{ "Type": { "text": "añ" } }"#]));
	assert_eq!(engine.ctx().events, ["Inserted('a')", "Inserted('ñ')"]);
}

#[test]
fn a_focused_container_takes_keys() {
	let mut engine = mount(Log::default(), async move |ctx| {
		let mut well = ctx
			.element("well")
			.container(|c| c.width(100.into()).height(20.into()).focusable(true))
			.await;
		loop {
			let event = utils::r#async::select_biased! {
				_ = well.on(Events::Actuated) => "accepted".to_owned(),
				key = well.on_key(Key::Escape) => format!("{:?}", key.key),
			};
			ctx.with(|log| log.add(event)).await;
		}
	});
	let posted = interactions(&[
		r#"{ "Focus": { "element": ["well"] } }"#,
		r#"{ "Press": { "key": "Enter" } }"#,
		r#"{ "Press": { "key": "Escape" } }"#,
	]);
	play(&mut engine, posted);
	assert_eq!(engine.ctx().events, ["accepted", "Escape"]);
}

#[test]
fn a_menu_request_reaches_the_row_around_what_it_lands_on_and_clicks_nothing() {
	let mut engine = mount(Log::default(), async move |ctx| {
		let mut row = ctx.element("row").container(|c| c.size(40.into()).hit_testable(true)).await;
		let mut name = row.element("name").container(|c| c.size(20.into()).hit_testable(true)).await;
		loop {
			let event = select! {
				_ = row.on(Events::MenuRequested) => "menu",
				_ = name.on(Events::Actuated) => "clicked",
			};
			ctx.with(move |log| log.add(event)).await;
		}
	});
	play(&mut engine, interactions(&[r#"{ "Menu": { "element": ["row", "name"] } }"#]));
	assert_eq!(engine.ctx().events, ["menu"]);
}
