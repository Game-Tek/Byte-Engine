//! Run with `cargo bench -p byte-engine --bench availability_graph`.

use byte_engine::rendering::pipelines::visibility::{RenderableMaterials, ResourceReadiness};
use divan::{Bencher, counter::ItemsCount};
use utils::{AvailabilityGraph, AvailabilityHandle};

const TEXTURE_CAPACITY: usize = 1024;
const MATERIAL_CAPACITY: usize = 1024;

fn main() {
	divan::main();
}

/// Creates `object_count` ready single-material renderables backed by one shared material and texture.
fn graph_fixture(object_count: usize) -> (AvailabilityGraph<u32>, AvailabilityHandle, Vec<AvailabilityHandle>) {
	let mut graph = AvailabilityGraph::with_capacity(object_count + 2, object_count + 1);
	let texture = graph.get_or_insert(0, true);
	let material = graph.get_or_insert(1, true);
	graph.add_dependency(material, texture).unwrap();
	let objects = (2..object_count as u32 + 2)
		.map(|key| {
			let object = graph.get_or_insert(key, true);
			graph.add_dependency(object, material).unwrap();
			object
		})
		.collect();
	(graph, material, objects)
}

fn readiness_fixture(object_count: usize) -> (ResourceReadiness, Vec<RenderableMaterials>) {
	let mut readiness = ResourceReadiness::new(TEXTURE_CAPACITY, MATERIAL_CAPACITY);
	readiness.set_texture_ready(0, true);
	readiness.set_material(0, [0], true);
	let objects = (0..object_count)
		.map(|_| readiness.add_renderable([0]).unwrap())
		.collect();
	(readiness, objects)
}

fn readiness_multi_fixture(object_count: usize) -> (ResourceReadiness, Vec<RenderableMaterials>) {
	let mut readiness = ResourceReadiness::new(TEXTURE_CAPACITY, MATERIAL_CAPACITY);
	for texture in 0..4 {
		readiness.set_texture_ready(texture, true);
	}
	for material in 0..4 {
		readiness.set_material(material, [material], true);
	}
	let objects = (0..object_count)
		.map(|_| readiness.add_renderable([0, 1, 2, 3]).unwrap())
		.collect();
	(readiness, objects)
}

#[divan::bench(args = [1, 128, 1024, 16384])]
fn graph_cached_ready_reads(bencher: Bencher, object_count: usize) {
	let (graph, _, objects) = graph_fixture(object_count);
	bencher.counter(ItemsCount::new(object_count)).bench_local(|| {
		for object in &objects {
			divan::black_box(graph.is_ready(*object));
		}
	});
}

#[divan::bench(args = [1, 128, 1024, 16384])]
fn readiness_single_ready_reads(bencher: Bencher, object_count: usize) {
	let (readiness, objects) = readiness_fixture(object_count);
	bencher.counter(ItemsCount::new(object_count)).bench_local(|| {
		for object in &objects {
			divan::black_box(readiness.is_renderable_ready(*object));
		}
	});
}

#[divan::bench(args = [1, 128, 1024, 16384])]
fn readiness_multi4_ready_reads(bencher: Bencher, object_count: usize) {
	let (readiness, objects) = readiness_multi_fixture(object_count);
	bencher.counter(ItemsCount::new(object_count)).bench_local(|| {
		for object in &objects {
			divan::black_box(readiness.is_renderable_ready(*object));
		}
	});
}

#[divan::bench(args = [1, 128, 1024, 16384])]
fn graph_shared_resource_transitions(bencher: Bencher, object_count: usize) {
	let (mut graph, resource, _) = graph_fixture(object_count);
	bencher.counter(ItemsCount::new(object_count * 2)).bench_local(|| {
		graph.set_available(resource, false);
		graph.set_available(resource, true);
	});
}

#[divan::bench(args = [1, 128, 1024, 16384])]
fn readiness_shared_resource_transitions(bencher: Bencher, object_count: usize) {
	let (mut readiness, _) = readiness_fixture(object_count);
	bencher.counter(ItemsCount::new(object_count * 2)).bench_local(|| {
		readiness.set_material_drawable(0, false);
		readiness.set_material_drawable(0, true);
	});
}

#[divan::bench(args = [128, 1024, 4096])]
fn graph_late_material_adoption_4_textures(bencher: Bencher, object_count: usize) {
	let mut graph = AvailabilityGraph::with_capacity(object_count + 5, object_count + 4);
	let textures = [0, 1, 2, 3].map(|key| graph.get_or_insert(key, true));
	let material = graph.get_or_insert(4, false);
	for key in 5..object_count as u32 + 5 {
		let object = graph.get_or_insert(key, true);
		graph.add_dependency(object, material).unwrap();
	}
	bencher.bench_local(|| {
		graph.set_available(material, false);
		graph.clear_dependencies(material).unwrap();
		for texture in textures {
			graph.add_dependency(material, texture).unwrap();
		}
		graph.set_available(material, true);
	});
}

#[divan::bench(args = [128, 1024, 4096])]
fn readiness_late_material_adoption_4_textures(bencher: Bencher, object_count: usize) {
	let mut readiness = ResourceReadiness::new(TEXTURE_CAPACITY, MATERIAL_CAPACITY);
	for texture in 0..4 {
		readiness.set_texture_ready(texture, true);
	}
	for _ in 0..object_count {
		readiness.add_renderable([0]).unwrap();
	}
	bencher.bench_local(|| {
		readiness.set_material(0, [0, 1, 2, 3], true);
	});
}

#[divan::bench(args = [128, 1024, 4096])]
fn graph_batch_teardown(bencher: Bencher, object_count: usize) {
	bencher
		.counter(ItemsCount::new(object_count))
		.with_inputs(|| {
			let (graph, _, _) = graph_fixture(object_count);
			graph
		})
		.bench_local_values(|mut graph| {
			for key in 2..object_count as u32 + 2 {
				divan::black_box(graph.remove(&key).unwrap());
			}
		});
}

#[divan::bench(args = [128, 1024, 4096])]
fn readiness_single_batch_teardown(bencher: Bencher, object_count: usize) {
	bencher
		.counter(ItemsCount::new(object_count))
		.with_inputs(|| readiness_fixture(object_count))
		.bench_local_values(|(mut readiness, objects)| {
			for object in objects {
				readiness.remove_renderable(object);
			}
		});
}

#[divan::bench(args = [128, 1024, 4096])]
fn readiness_multi4_batch_teardown(bencher: Bencher, object_count: usize) {
	bencher
		.counter(ItemsCount::new(object_count))
		.with_inputs(|| readiness_multi_fixture(object_count))
		.bench_local_values(|(mut readiness, objects)| {
			for object in objects {
				readiness.remove_renderable(object);
			}
		});
}
