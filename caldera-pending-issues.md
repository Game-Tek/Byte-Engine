# Caldera: pending issues

Reference for whoever fixes what is left after baking and streaming all of Activision's Caldera map. Written 2026-12-18 at commit `99f915cf3` on branch `claude/scene-to-screen-041055`. Line numbers are from that commit. Issues 1 and 2 were fixed afterward, and their sections say what changed and what limits the bake now.

Every number is marked by where it comes from:

- **Measured**: read from a run, a profile, or the store.
- **Benchmark**: from the synthetic test in [Appendix B](#appendix-b-index-write-benchmark), not from a real bake.
- **Estimate** or **hypothesis**: not tested.

| # | Issue | Effect | State |
| --- | --- | --- | --- |
| [1](#1-the-index-limited-large-bakes-fixed) | The store's index limited large bakes | The whole map baked in 52 min, on about one core | Fixed: about 19 min. See [what limits the bake now](#what-limits-the-bake-now) |
| [2](#2-mesh-records-held-a-copy-of-their-material-fixed) | Mesh records held a copy of their material | About 5 KB a mesh in the index | Fixed: a mesh stores its variants' IDs |
| [3](#3-meshes-go-missing-when-geometry-buffers-are-full) | Meshes go missing when geometry buffers are full | 14 warnings in one flight | Deferred by the user |
| [4](#4-large-segments-cause-hitches) | Large segments cause hitches | Ticks of up to 54 ms | Deferred by the user |
| [5](#5-development-builds-recheck-the-whole-stage) | Development builds recheck the whole stage | About 30 s to settle instead of 4 | In `todo.md` |
| [6](#6-large-meshes-need-a-large-staging-buffer) | Large meshes need a 256 MiB staging buffer | About 250 MB of memory | In `todo.md` |
| [7](#7-proxy-memory-around-a-moving-viewpoint) | Proxy memory around a moving viewpoint | Unknown | The user declined the measurement for now |
| [8](#8-stage-cameras-are-ignored) | Stage cameras are ignored | Views are typed in by hand | In `todo.md` |
| [9](#9-smaller-findings) | Smaller findings | Misleading messages, unplaced meshes, one folder with 905,548 files | Noticed, not investigated |

Issues 1 and 2 are fixed. For bake time, start with composing the stage, in [what limits the bake now](#what-limits-the-bake-now).

## 1. The index limited large bakes (fixed)

The whole map took 52 minutes to bake on about one core, because every mesh was saved to the store's index in a write of its own, at a key unrelated to its neighbors', in an index 11 times its cache. Three changes fixed it together:

- **Neighboring keys.** A UID is 8 bytes of the MD5 of the ID up to its fragment, then 8 bytes of the MD5 of the fragment (`resource_id.rs`). The resources of one source file sit together in every table.
- **One write for a group.** `BakeContext::store_group` stores up to `STORE_GROUP_RESOURCES` (256) resources through `ResourceTransaction::commit_all`, which publishes them and the records that tie them to their producer in one ReDB write. `bake_layer_meshes` (`usd/mod.rs`) and `cells::cut` use it.
- **Small records.** See [issue 2](#2-mesh-records-held-a-copy-of-their-material-fixed).

A fourth fault showed once the index stopped limiting the bake: `BakeMemoryBudget` woke every paused root bake each time any bake returned memory. A stage links thousands of meshes, so thousands of roots woke, found the budget full, and waited again. The budget now wakes only as many as fit, oldest first (`bake_memory.rs`).

Measured on the whole map, Mac M4 with 16 GB, files mode:

| | Before | Now |
| --- | --- | --- |
| Time | 3,115 s (52 min) | 1,111 and 1,152 s in two runs (about 19 min) |
| Composing the stage | 434 s | 395 to 434 s |
| Storing | 2,650 s, about 1 core | 677 and 757 s, 8 to 10 cores |
| Layers baked each minute | 3,500, falling to about 250 | 3,300 to 5,800 until the last two minutes |
| Peak resident memory | 4,437 MB | 4,909 and 5,203 MB |
| `resources.db` | 11.2 GB | 3.7 GB |
| Store | 19 GB | 13 GB |
| One layer of 5,853 meshes (`hotel.json`) | 12.4 s, 23 CPU-s | 5.1 s, 7 CPU-s |
| A second bake with nothing changed | Not measured | 3 s |

Both bakes store the same resources: 38,081 layers, 9,135 cells, proxies, and others, 20,672 proxy tries, 6,120 warnings. The viewer shows the same pictures: the island within 2 s at 985 MB, the ruins settled in 6 s at 1,253 MB, and the flight peaking at 1,295 MB, against 1,674 MB before.

## 2. Mesh records held a copy of their material (fixed)

A stored mesh named each material variant with a `ReferenceModel`, which holds the variant's whole record, and that record holds its material's, with its shaders'. The median mesh record was 5,062 bytes. `Mesh::materials` and `MeshModel::materials` now hold `Link`s, which store the ID alone. A bake that needs a variant's alpha mode reads it with `BakeContext::bake_dependencies`, as `bake_proxy` (`cells.rs`) does, which also makes the variant an input.

Every other `ReferenceModel` field stores a copy in the same way: a variant's material, a material's shaders, a mesh's skeleton. There are few of those records, so they cost little here. Not changed.

## What limits the bake now

Measured on the 1,111 s bake, from the log and from profiles of the running baker. The second run stored for 757 s while other programs ran.

| Part | Time | What limits it |
| --- | --- | --- |
| Composing the stage | 395 to 434 s | One thread |
| Storing | 677 s | The processors: 7.4 of 10 cores simplify meshes (`meshopt`) |
| Of storing: creating payload files | About 1.6 cores | `openat`, `rename`, `fstat`, `close` |
| Of storing: writing the index | 0.3 cores | Nothing |
| Proxies after the last layer | 47 s | In the last minute, proxies take about 3.5 of 12 busy cores: 1.6 simplify, 1.1 read stored meshes, 0.8 pack. Layers still take 7.7 |

**Composing** is the largest part left. Four 20 s profiles of its thread, at 50, 150, 250, and 350 s (measured):

- 40% composes prims inside the `openusd` crate (`Stage::filtered_children`, `IndexCache`).
- 25% waits for a layer's bytes. `SourceReader::read` (`asset_handler.rs`) sends each read to the bake and blocks. The bake checks the file's version twice, maps it, hashes it, and copies it. The worker is busy for two thirds of that wait, and the rest is the round trip.
- 22% reads attributes: tokens, transforms, and whether a value is authored.
- 3% reads points to measure meshes. Taking bounds from baked meshes instead would save little.

The baker's memory grows from 0.8 GB to 3.7 GB in the first 230 s of composing and stays there. What holds it wasn't measured: the 6.4 million placements found so far, or the part of the stage in memory.

The bake now hashes a source it reads more than once only the first time (`TrackingStorageBackend::tracked`), which saved about 20 s.

**Direction (not built):** walk the stage on several threads. `place_meshes` (`usd/stage.rs`) already closes the stage and opens it again every 131,072 prims, carrying only the paths left to visit, so those paths can be shared out. Each thread needs a stage and a `Walk` of its own, the distinct meshes merged by ID afterward, and the placements put back in one fixed order, because a level's bytes depend on it. Measure what one part of the stage holds in memory first, because several at once must fit.

**Packed mode** (`--storage-mode packed`) baked the map in 870 s, with 456 s of storing against 677 s, and a 10 GB store. One run each, so treat the gap as a sign and not a size. An application can't open that store: `GraphicsApplication` asks for files mode (`application/graphics/mod.rs:354`), and packed mode can't hold GPU-loaded encodings. Reading a packed resource also takes the allocator's lock (`ReDBStorageBackend::read_location`), where 0.4 cores waited.

**A busy bake can fail to start the Metal compiler.** The packed run failed two engine shaders with "Failed to invoke the Metal compiler", and a second bake compiled both. The other runs didn't show it. The error now names the system's reason (`msl_shader_compiler.rs`), so the next occurrence says why. Not reproduced.

**Meshes nothing places** are about 19% of the mesh work. See [smaller findings](#9-smaller-findings).

## What limits the viewer now

A 6 s profile of the ruins view while it settles, in a release build (measured). One thread loads every mesh, the lane of `rendering/resources/loading`, and it's busy 86% of that time:

| Share of the thread | Work |
| --- | --- |
| 55% | Preparing meshes for the GPU: `PreparedMesh::from_loaded` (`visibility/geometry/prepare.rs`). Walking triangles is 26%, of which 8% makes face normals for meshes that store none, and writing meshlet vertices is 7% |
| 13% | Reading the store: mapping each payload file is 7.6%, and reading mesh records 5.4% |
| 12% | Waiting |

In this view the store doesn't limit the viewer: one thread of mesh preparation does. With the old store, a profile of the flight showed that thread blocked in file calls 47% of the time; the flight wasn't profiled again. **Direction (not built):** prepare meshes on more than one thread.

## 3. Meshes go missing when geometry buffers are full

### Symptom

Measured: the 2.8 km flight in 36 s logged 14 warnings, each for a mesh that isn't drawn:

> Visibility geometry placement failed. The most likely cause is that the vertex index buffer has no free range for the mesh's coarsest detail levels

The buffers held 12,582,912 vertices, vertex indices, and triangles, and 262,144 meshlets and levels.

### Cause

- `append_mesh` (`crates/byte-engine/src/rendering/pipelines/visibility/geometry/mod.rs:553`) rejects a new mesh when any stream has no free range.
- The loader then reports `MeshUnavailable`, and `manager/adoption.rs:178` removes the mesh's instances. Nothing asks for the mesh again until something creates its renderables again.
- A load of *finer* levels that finds no room behaves differently: `MeshResidencies::without_room` (`geometry/residency.rs:209`) releases the finer levels that went unwanted the longest, and asks again later.

### Direction

Let a new mesh's coarsest levels use the same path: release a victim, wait for the frames in flight, and retry, instead of failing for good. Not having the coarsest levels is worse than losing finer ones elsewhere. The user deferred this choice, so confirm before building it.

The warning's first sentences also mislead. They blame "a missing or invalid mesh asset" and say to fix the asset, while the real cause follows at the end. Separate the two cases.

## 4. Large segments cause hitches

Measured on an M4 in an optimized build, for a level of 38,025 meshes, the size of Caldera's largest 128 m cell, against ticks of about 10 ms:

| Event | Ticks |
| --- | --- |
| The level arrives | 38 to 54 ms, then 36 to 40 ms, then 17 to 22 ms |
| The level leaves | One of 33 to 37 ms |

Spawning takes 13 to 20 ms of the first tick, and `SceneGraph::cascade` takes 23 to 26 ms of the last. The renderer taking in the instances is the rest.

Two directions are in `todo.md`: spread arrival and departure over several ticks, or keep cells small enough. The proxy already covers the cell until its level is ready, so a spread-out arrival can stay invisible if the swap waits for the last part. The user deferred this twice.

## 5. Development builds recheck the whole stage

Measured over `map_ruins` with its terrain tile: the view settles in about 30 s in a development build, in 4 s with `AssetManager::verify_once`, and in 2 to 4 s in a release build.

- Every root request advances `epoch` (`crates/resource-management/src/asset/manager.rs:993`, and `refresh` at line 863 for a request the store already answered), so freshness is checked again.
- A cell or proxy is an output of its whole stage's bake, whose inputs are every layer the stage reaches. One cell therefore checks every layer.

The rule to preserve is in the epoch entry of `docs/develop/resource-management/assets.mdx`: the next request finds a change the watcher missed. The fix needs a rule that keeps this without checking a whole stage for each cell. `verify_once` (`asset/manager.rs:336`) is the workaround when sources hold still.

## 6. Large meshes need a large staging buffer

`STAGING_BYTE_COUNT` (`crates/byte-engine/src/rendering/resources/loading/loader.rs:47`) is 256 MiB so that the ground of one terrain tile fits. It added about 250 MB of memory in that scene (measured).

- `ResourcePlan` (`visibility/geometry/prepare.rs:492`) prepares a whole mesh in one lease.
- A load of finer levels reads each level's streams for the whole mesh, even when one primitive asked.

Prepare one primitive, or a few, for each lease. A primitive holds at most 65,536 vertices, so any mesh then fits, and the buffer can shrink again.

## 7. Proxy memory around a moving viewpoint

Never measured for a world this size. Known so far: the 60 smallest proxies of `map_ruins` hold 1.8 million triangles, at 88 bytes each in the store with their detail levels, and a ring of cells can hold two to three times as many. During the flight the whole process peaked at 1,674 MB resident (measured), so nothing is urgent.

If it turns out too high, let the renderer unload proxies' finer detail levels sooner, or store their vertices smaller.

## 8. Stage cameras are ignored

The USD bake reads no `UsdGeom.Camera`, so views are typed in by hand. Caldera has cameras under `/cameras`, such as `map_capital_square`. Read them as a level kind, spec first in `docs/reference/assets/usd.mdx`.

## 9. Smaller findings

Noticed while working. None was investigated unless it says so.

- **Errors when an application closes.** The viewer logged 352 errors in the second it closed, one for each waiting segment: "Segment level '…' could not be loaded, so its proxy stays. The most likely cause is that the segment load worker isn't running." (`crates/byte-engine/src/gameplay/segment.rs:369`). `try_send` fails because the worker stopped before the system did. Likely fix: don't report a closed queue as an error while shutting down, and log once instead of once per segment.
- **Meshes nothing places are baked.** A request for one mesh stores every mesh of its layer. The layers hold 849,300 mesh specs, against about 690,000 meshes the old bake stored, so about 160,000 are extra, mostly in `cliffs_set_*` files. This is specified in `docs/reference/assets/usd.mdx` ("Unplaced meshes"), so treat it as a tradeoff. If disk use matters, the stage knows which meshes it places.
- **One folder holds 905,548 payload files.** Listing it with file details took 73 s, and deleting the previous store took about 3 minutes (measured). During the bake, about 1.4 threads were always inside `openat`. `--storage-mode packed` puts payloads in one file; see [what limits the bake now](#what-limits-the-bake-now).
- **The baker's memory.** Its footprint was about 5 GB late in the bake, long after the stage was composed. What holds it wasn't measured. ReDB's cache explains 1 GB. Others to check: the `stored` and `checked` sets in `manager.rs`, and `unsynced_payloads` (`redb.rs:34`), which keeps a path for each payload until the final `persist`.
- **A large layer is held in memory whole.** `bake_layer_meshes` triangulates every mesh of a layer before it stores any, because the parsed layer can't cross an `await`. It caused no problem here.
- **A store reads as corrupt after a writer exits uncleanly.** After the viewer or another writer exits without a durable commit, `beld inspect` and other read-only opens report the store as corrupt and say to delete it ("Database repair aborted"). A writable open repairs it in 3 s and the data is intact (measured on a clone of an 11 GB index). A read-only open can't repair, so the message is wrong about the cause and the fix. Not fixed.
- **Lint warnings in code this work didn't touch:** `editor/shell.rs:1159`, `editor/shell/graph_view.rs:614`, and `visibility/manager/mod.rs:2033`, all in `byte-engine`.

## Decisions not to reopen

- The index itself isn't compressed. The user ruled it out.
- Gameplay owns world segments and proxies. The renderer only reports whether things are ready.
- Caldera's data has a non-commercial license. Never commit any of it.

## Appendix A: baking and viewing the map

**Data:** a clone of github.com/Activision/caldera, outside the repository, linked as `assets/caldera`. The engine's own assets are linked as `assets/byte_engine`.

`assets/whole.usda`:

```
#usda 1.0
(
    defaultPrim = "world"
    metersPerUnit = 0.0254
    upAxis = "Z"
    subLayers = [ @./caldera/map_source/mp_wz_island.usd@ ]
)
```

- `assets/whole.usda.bead` contains `{ cells: { size: 32 } }`.
- `whole.json` contains `{ "resources": { "roots": ["whole.usda", "byte_engine/*"] } }`.
- For the one-layer test, `hotel.usda` has the sublayer `./caldera/map_source/prefabs/br/wz_vg/mp_wz_island/commercial/hotel_01/ext_01.usd`, no BEAD file, and the root `hotel.usda`.

The baker is an ordinary `beld` with the engine's handlers, built in release mode as a temporary example of `byte-engine`:

```rust
use byte_engine::application::graphics::configure_default_baking;

fn main() -> std::process::ExitCode {
	resource_management::tools::beld::run(&[], configure_default_baking)
}
```

Run it as `beld --config whole.json -s assets -d store bake`.

**Before a run:**

- Allow 15 GB of free disk and 20 minutes.
- Cap the baker's memory, and close what you can. Memory pressure changes the result.
- Set `RUST_LOG=info,resource_management::asset::manager=trace` to log each finished bake.
- A store opens only in a program built from the same `resource-management` code, tests included.

**Views** (position, then direction): the whole island from `0,1500,-2600` toward `0,-0.55,1`, and the ruins from `-1010,62,300` toward `0.3,-0.15,1`. The flight starts at `-1500,200,-500`, looks toward `0.9,-0.3,0.43`, and ends at `1000,280,700` after 36 s.

**Reference results:** the island appears within 2 s at 985 MB, the ruins settle in 6 s at 1,253 MB, and the flight peaks at 1,295 MB.

## Appendix B: index write benchmark

It stores records shaped like a mesh's in a **copy** of a finished index, in four of the tables a mesh writes. It has one thread, no payloads, and no readers, so use it to compare designs and not to predict bake times.

Put it in `crates/resource-management/examples`, build it in release mode, and run it on a copy:

```bash
EVICT=1 ./group_bench copy-of-resources.db 8 1x5000 256x5000 256c5000 256c1000
```

The second argument is the seconds for each case, after 3 s of warm-up. A case is `<group>x<bytes>` for random keys or `<group>c<bytes>` for neighboring ones. `EVICT` keeps dropping the file from the system's cache, to imitate a Mac short of memory.

```rust
//! Temporary: times storing mesh-like records in a copy of a real index, with one write for each group of records.
use redb::{Durability, ReadableTable, TableDefinition as T};
use std::time::{Duration, Instant};
unsafe extern "C" { fn proc_pid_rusage(pid: i32, flavor: i32, info: *mut u64) -> i32; fn mmap(a: *mut u8, l: usize, p: i32, f: i32, fd: i32, o: i64) -> *mut u8; fn msync(a: *mut u8, l: usize, f: i32) -> i32; }
/// Bytes this process read from and wrote to the disk.
fn io() -> (u64, u64) { let mut b = [0u64; 64]; unsafe { proc_pid_rusage(std::process::id() as i32, 4, b.as_mut_ptr()) }; (b[18], b[19]) }
fn next(state: &mut u64) -> u64 { *state = state.wrapping_add(0x9e3779b97f4a7c15); let mut z = *state; z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb); z ^ (z >> 31) }
fn uid(state: &mut u64) -> [u8; 16] { let mut k = [0; 16]; k[..8].copy_from_slice(&next(state).to_le_bytes()); k[8..].copy_from_slice(&next(state).to_le_bytes()); k }
fn main() {
	let args: Vec<String> = std::env::args().collect();
	let (seconds, configs) = (args[2].parse::<u64>().unwrap(), &args[3..]);
	let start = Instant::now();
	let db = redb::Database::open(&args[1]).unwrap();
	println!("opened in {:.1} s", start.elapsed().as_secs_f64());
	// With EVICT set, a thread keeps dropping the file from the system's cache, as a Mac short on memory does.
	if std::env::var_os("EVICT").is_some() {
		use std::os::fd::AsRawFd;
		let file = std::fs::File::open(&args[1]).unwrap(); let len = file.metadata().unwrap().len() as usize;
		std::thread::spawn(move || { let map = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, file.as_raw_fd(), 0) }; assert!(map as isize != -1);
			loop { assert_eq!(unsafe { msync(map, len, 0x2 | 0x10) }, 0); std::thread::sleep(Duration::from_millis(200)); } });
	}
	let mut rng = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
	for config in configs {
		// `c` in place of `x` keeps the records of one group together, by starting their keys with the producer's.
		let clustered = config.contains('c'); let (group, size) = config.split_once(['x', 'c']).unwrap();
		let (group, size): (usize, usize) = (group.parse().unwrap(), size.parse().unwrap());
		let value: Vec<u8> = vec![7; size]; let provenance = vec![3u8; 244]; let id = "x".repeat(120);
		// Fill the cache with pages of this run's kind first, so each run starts in a steady state.
		let (mut begin, mut before, mut count, mut warm) = (Instant::now(), io(), 0usize, true);
		loop {
			let producer = uid(&mut rng);
			let mut write = db.begin_write().unwrap(); write.set_durability(Durability::None).unwrap();
			{
				let mut resources = write.open_table(T::<[u8; 16], &[u8]>::new("resources")).unwrap();
				let mut classes = write.open_table(T::<&[u8], [u8; 16]>::new("resource-class-index")).unwrap();
				let mut records = write.open_table(T::<[u8; 16], &[u8]>::new("resource-provenance")).unwrap();
				let mut outputs = write.open_table(T::<[u8; 32], &str>::new("resource-outputs")).unwrap();
				for _ in 0..group {
					let mut key = uid(&mut rng); if clustered { key[..8].copy_from_slice(&producer[..8]); }
					assert!(resources.get(&key).unwrap().is_none());
					resources.insert(&key, value.as_slice()).unwrap();
					let mut class = b"Mesh\0".to_vec(); class.extend(key); classes.insert(class.as_slice(), key).unwrap();
					records.insert(&key, provenance.as_slice()).unwrap();
					let mut row = [0; 32]; row[..16].copy_from_slice(&producer); row[16..].copy_from_slice(&key);
					outputs.insert(&row, id.as_str()).unwrap();
				}
			}
			write.commit().unwrap(); count += group;
			if warm && begin.elapsed() > Duration::from_secs(3) { warm = false; begin = Instant::now(); before = io(); count = 0; }
			if !warm && begin.elapsed() > Duration::from_secs(seconds) { break; }
		}
		let t = begin.elapsed().as_secs_f64(); let after = io();
		println!("groups of {group:>4}, {size:>4}-byte records, {}: {:>7.0} records/s, {:>6.1} KB written and {:>6.1} KB read for each", if clustered { "together" } else { "apart   " }, count as f64 / t, (after.1 - before.1) as f64 / count as f64 / 1e3, (after.0 - before.0) as f64 / count as f64 / 1e3);
	}
	std::process::exit(0);
}
```
