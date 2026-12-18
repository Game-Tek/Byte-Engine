# Caldera: pending issues

Reference for whoever fixes what is left after baking and streaming all of Activision's Caldera map. Written 2026-12-18 at commit `99f915cf3` on branch `claude/scene-to-screen-041055`. Line numbers are from that commit.

Every number is marked by where it comes from:

- **Measured**: read from a run, a profile, or the store.
- **Benchmark**: from the synthetic test in [Appendix B](#appendix-b-index-write-benchmark), not from a real bake.
- **Estimate** or **hypothesis**: not tested.

| # | Issue | Effect | State |
| --- | --- | --- | --- |
| [1](#1-the-index-limits-large-bakes) | The store's index limits large bakes | The whole map bakes in 52 min, on about one core | Cause measured, fix benchmarked, not built |
| [2](#2-mesh-records-hold-a-copy-of-their-material) | Mesh records hold a copy of their material | About 5 KB a mesh in the index | Fix known. The user said "not now" when asked, then that the slowdowns get fixed later |
| [3](#3-meshes-go-missing-when-geometry-buffers-are-full) | Meshes go missing when geometry buffers are full | 14 warnings in one flight | Deferred by the user |
| [4](#4-large-segments-cause-hitches) | Large segments cause hitches | Ticks of up to 54 ms | Deferred by the user |
| [5](#5-development-builds-recheck-the-whole-stage) | Development builds recheck the whole stage | About 30 s to settle instead of 4 | In `todo.md` |
| [6](#6-large-meshes-need-a-large-staging-buffer) | Large meshes need a 256 MiB staging buffer | About 250 MB of memory | In `todo.md` |
| [7](#7-proxy-memory-around-a-moving-viewpoint) | Proxy memory around a moving viewpoint | Unknown | The user declined the measurement for now |
| [8](#8-stage-cameras-are-ignored) | Stage cameras are ignored | Views are typed in by hand | In `todo.md` |
| [9](#9-smaller-findings) | Smaller findings | Misleading messages, unplaced meshes, one folder with 905,548 files | Noticed, not investigated |

Start with 1 and 2 together: they touch the same records, and both invalidate existing stores.

## 1. The index limits large bakes

### Symptom

Measured on the whole map, Mac M4 with 16 GB:

| | Before layers were read once | Now |
| --- | --- | --- |
| Time | 2,746 s (46 min) | 3,115 s (52 min) |
| Peak resident memory | 6,293 MB | 4,437 MB |
| `resources.db` | 9 GB | 11.2 GB |
| Payload files | About 700,000 | 905,548, 7.5 GB |
| One layer of 5,853 meshes (`hotel.json`) | 68.2 s, 405 CPU-s | 12.9 s, 22 CPU-s |

The two whole-map runs aren't a clean comparison. The new one stores about 200,000 more resources (about 160,000 [meshes nothing places](#9-smaller-findings) and an empty level for each of 38,081 layers), and the Mac was short of memory: swap reached 4.4 of 5.1 GB, and 3.2 GB of the baker's memory was compressed.

Composing the stage takes the first 7 minutes or so on one thread. Storage then starts fast and collapses as the index grows. Resources stored per second, from payload modification times (measured):

| Clock | 18:03 | 18:04 | 18:05 | 18:06 | 18:07 | 18:08 | 18:10 | 18:13 | 18:17 and later |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Per second | 719 | 847 | 1,088 | 1,043 | 754 | 504 | 405 | 312 | 160 to 300, mostly 240 |

### Cause

**The index writer is saturated.** A 4-second profile at about 18:24 showed, as a share of wall time (measured):

| Where | Share |
| --- | --- |
| Holding the write lock | 98% |
| of that, inside `commit`, in `pwrite` | 73% of wall time |
| of that, reading and changing tables, mostly `pread` | 25% of wall time |
| Threads waiting in `begin_write` | 6.9 on average |

The process used about one core and read about 45 to 55 MB/s from disk.

Three facts combine to make each write expensive:

1. **One write for each resource.** `commit_resource` (`crates/resource-management/src/resource/storage_backend/redb.rs:1220`) opens a transaction, stores one resource, and commits. ReDB allows one writer at a time.
2. **`Durability::None` doesn't make a commit cheap.** It skips only the flush. The commit still writes every changed page, and ReDB's own `write_barrier` has a TODO that says so (`redb-4.1.0/src/tree_store/page_store/cached_file.rs:406`).
3. **Keys are random.** A resource's key is the MD5 of its whole ID (`crates/resource-management/src/resource/resource_id.rs:13`). Two meshes of one file therefore land in unrelated places of each table, so each write touches pages of its own in the resource, class, property, and provenance tables. The index is many times ReDB's default cache of 1 GB, so most of those pages come from disk.

**Memory pressure makes it worse.** The bake settled near 240 resources a second, while the benchmark of the same pattern reaches about 1,080 with the system's file cache dropped and 2,950 with it. The rest of the gap isn't explained. Candidates: payload writes competing for the disk, concurrent readers that keep pages from being reused, and `pwrite` into pages the system evicted, which must be read first.

### Grouping writes alone doesn't fix it

An earlier version of the `todo.md` entry proposed only grouping. The benchmark shows grouping and neighboring keys are needed **together** (benchmark, on a copy of the finished 11.2 GB index, with the file cache dropped):

| Group | Record | Keys | Records/s | Written each | Read each |
| --- | --- | --- | --- | --- | --- |
| 1 (today) | 5,000 B | Random (today) | 1,090 | 84 KB | 120 KB |
| 1 | 5,000 B | Neighbors | 1,059 | 100 KB | 126 KB |
| 24 | 5,000 B | Random | 1,269 | 63 KB | 96 KB |
| 256 | 5,000 B | Random | 1,332 | 75 KB | 103 KB |
| **24** | 5,000 B | **Neighbors** | **13,668** | 5.4 KB | 5.2 KB |
| **256** | 5,000 B | **Neighbors** | **9,642** | 10 KB | 0.5 KB |
| **24** | 1,000 B | **Neighbors** | **16,773** | 2.3 KB | 2.3 KB |
| **256** | 1,000 B | **Neighbors** | **32,490** | 2.4 KB | 0.4 KB |

24 is this map's average: 905,548 resources over 38,081 layers. The 24 rows ran while another program read the disk, so compare them with each other, not with the 256 rows.

### Proposed fix

**Part A: keep one file's resources together.** Build the UID from two hashes instead of one: the first 8 bytes from the base of the ID (before `#`), the last 8 from the fragment.

- Change `From<&str> for ResourceId`. It is the only place a UID is computed; `transaction.rs:109` recomputes it as a check.
- The UID stays 16 bytes and 32 hexadecimal digits, so payload names, `beld inspect <uid>`, and every table key keep their shape.
- The class index, property index, and `resource-outputs` keys end in the UID, so they cluster too.
- Cells and proxies of one stage also become neighbors, which may help reads while streaming (hypothesis).
- Two files share a prefix only when their 64-bit base hashes collide, which is negligible at this scale. `commit_resource` already reads an existing record before replacing it, so it can assert that the stored ID is the same.
- Spec first: the UID row in `docs/reference/resource-store.mdx:147` says "The MD5 of the ID". Update the test `string_ids_use_stable_md5_bytes_and_hex_round_trip` in the same file as the type.

**Part B: store a layer's meshes in one write.** `bake_layer_meshes` (`crates/resource-management/src/asset/handler/implementations/models/usd/mod.rs:197`) has every mesh of a layer in hand and stores them one by one.

- Give the storage backend a commit that takes several finished payloads, and make the single commit a group of one, so there is one code path. The per-resource body of `commit_resource` already works inside one open transaction.
- Write payloads first, concurrently, then commit their records together. Today each store waits for the one before it.
- Cap a group, for example at 256, so memory stays bounded by the cap and not by the layer.
- A leader that commits whatever other threads have queued ("group commit") needs no new API, but it mixes files. By the table above, that gains little.

**Keep these rules** (from `docs/develop/resource-management/assets.mdx` and `resources.mdx`):

- A resource and the records that tie it to its producer are published in the same write.
- A bake that fails or is cancelled still lists what it stored. Guarded by `a_resource_a_failed_bake_stored_is_removed_once_its_bake_no_longer_stores_it`.
- A request for a resource that a running bake stored waits for that bake. Guarded by `a_resource_a_running_bake_stored_waits_for_that_bake`.
- Provenance tables change only through `ProvenanceTables` (`redb.rs:1707`), and durable writes start with `begin_durable_write` (`redb.rs:1699`).
- The packed mode reserves and replaces ranges inside `commit_resource`. A group must do it for each resource.
- `MemoryStorageBackend` implements the same trait and must behave the same.

**Also worth a look**

- The bake of a layer with one mesh can't group. How many of the 38,081 layers are like that wasn't measured.
- Reading the same layers without storing anything took 31 CPU-s (measured), so storage is nearly all of the remaining time.
- A larger ReDB cache only moves the point where the rate drops, and memory is what this Mac lacks.

### How to check it

1. `hotel.json` (one layer, 5,853 meshes) bakes in about 13 s today. Most of the rest is one payload file per mesh, so expect a modest gain.
2. The whole map is the real test. Compare resources per second over time, not only the total: the rate should stay flat as the index grows.
3. At 38,081 commits instead of 905,548, and at today's 4 ms a commit, the index would take minutes instead of most of an hour (estimate).
4. Existing stores must be baked again. The store's code fingerprint already forces this for any change to the crate.

## 2. Mesh records hold a copy of their material

### Problem

`MeshModel::materials` (`crates/resource-management/src/resources/geometry/mesh.rs:217`) is a `Vec<ReferenceModel<VariantModel>>`. A `ReferenceModel` holds the whole serialized resource it names, so each mesh record contains its variant, that variant's material, and the interfaces of the material's shaders.

Measured: the median record is 5,062 bytes in the hotel store and 5,110 in the earlier whole-map store. Nearly every mesh of this map uses the same gray material, stored once as `767676.display_color#material.variant`. The resource table held 3.9 GB of records and 2.2 GB of empty page space for about 700,000 resources.

In the finished store, 905,547 records take 4.8 GB plus 2.9 GB of empty page space. A 5 KB record doesn't fit ReDB's 4 KB page, so it takes 8 KB. Records that fit several to a page would save more than the size of the copy.

### Who reads the copy

| Reader | Uses |
| --- | --- |
| `visibility/loader/mod.rs:1808` | Only the ID. The renderer requests each variant itself. |
| `gameplay/level/lightmap.rs:110` | Only the ID |
| `editor/shell/mesh_view.rs:170` | Only the ID |
| `mesh_references`, `resources/geometry/mesh.rs:228` | Only the ID |
| `cells.rs:582` (`merge`) | The ID, and it clones the reference into the proxy |
| `packing.rs:695` (`primitives_preserving_area`) | **The alpha mode**, from the materials passed to `finish` |

Only the last one needs the contents. For an ordinary mesh, those come straight from `bake_dependency` in the same bake. For a proxy, they come from the copy in the stored mesh, through `merge` and `commit_mesh` (`cells.rs:513`).

### Proposed fix

- Store only IDs in `Mesh::materials` and `MeshModel::materials`.
- Keep `finish` taking full references, since it needs the alpha mode, and write only their IDs.
- In `bake_proxy`, read each distinct variant with `BakeContext::bake_dependency::<VariantModel>` before `commit_mesh`. That also records the variant as an input of the proxy, so a changed alpha mode rebakes it.
- Update the `Mesh` row in `docs/reference/resource-store.mdx:243` first. It says "material variants by reference".

### Watch for

- `mesh_references` must still list the variants. Reachability, `beld bake --prune`, and the catalog depend on it.
- A mesh bake still depends on its variant, because it reads the alpha mode. That input must stay.
- A variant holds a copy of its material in the same way, and a material holds its shaders. Those are few per store, so they matter much less here.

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
- **One folder holds 905,548 payload files.** Listing it with file details took 73 s, and deleting the previous store took about 3 minutes (measured). During the bake, about 1.4 threads were always inside `openat`. `--storage-mode packed` puts payloads in one file and wasn't tried on this map.
- **The baker's memory.** Its footprint was about 5 GB late in the bake, long after the stage was composed. What holds it wasn't measured. ReDB's cache explains 1 GB. Others to check: the `stored` and `checked` sets in `manager.rs`, and `unsynced_payloads` (`redb.rs:34`), which keeps a path for each payload until the final `persist`.
- **A large layer is held in memory whole.** `bake_layer_meshes` triangulates every mesh of a layer before it stores any, because the parsed layer can't cross an `await`. It caused no problem here.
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

- Allow 20 GB of free disk and an hour.
- Cap the baker's memory, and close what you can. Memory pressure changes the result.
- Set `RUST_LOG=info,resource_management::asset::manager=trace` to log each finished bake.
- A store opens only in a program built from the same `resource-management` code, tests included.

**Views** (position, then direction): the whole island from `0,1500,-2600` toward `0,-0.55,1`, and the ruins from `-1010,62,300` toward `0.3,-0.15,1`. The flight starts at `-1500,200,-500`, looks toward `0.9,-0.3,0.43`, and ends at `1000,280,700` after 36 s.

**Reference results** for this commit: the island appears within 2 s at 990 MB, the ruins settle in 6 s at 1,304 MB, and the flight peaks at 1,674 MB.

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
