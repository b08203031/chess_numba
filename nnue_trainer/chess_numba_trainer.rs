// Standalone Rust Bullet trainer for chess_numba SCReLU NNUE (Stage 1 & Stage 2).
// Place in bullet/examples/chess_numba_trainer.rs and add an [[example]] entry in crates/bullet_lib/Cargo.toml.
//
// Run on Colab Pro (CUDA):
//   STAGE=1 DATA_PATH=data/farseerT75.binpack cargo run --release --features cuda --example chess_numba_trainer
//   STAGE=2 DATA_PATH=data/farseerT75.binpack cargo run --release --features cuda --example chess_numba_trainer
//
// Environment variables:
//   STAGE        : 1 = (768 -> 256)x2 -> 8 OB (plain), 2 = (10x768 hm -> 512)x2 -> 8 OB (factorised)
//   DATA_FORMAT  : "sfbinpack" (default) or "bullet"
//   DATA_PATH    : path to .binpack or comma-separated .bin/.data files
//   OUTPUT_DIR   : checkpoint output directory (default: "checkpoints")
//   NET_ID       : run name prefix (default: "chess_numba_s1" / "chess_numba_s2")
//   SUPERBATCHES : override superbatch count (default: 200 for Stage 1, 400 for Stage 2)
//   BPS          : batches per superbatch (default: 6104, batch_size=16384 => ~100M/sb? No, 100M/16384)
//   BATCH_SIZE   : batch size (default: 16384)
//   START_SB     : starting superbatch (default: 1)
//   SAVE_RATE    : checkpoint interval in superbatches (default: 20)
//   WDL          : game-result weight in WDL target blend (default: 0.4)
//   LR_START     : initial learning rate (default: 0.001)
//   LR_END       : final cosine learning rate (default: 0.00001)
//   THREADS      : loader worker threads (default: 4)
//   BUFFER_MB    : shuffle buffer size in MB (default: 1024)
//   RESUME       : optional checkpoint directory path to resume training from
//   PARITY_FENS  : optional text file of FENs; prints Bullet float cp evals and exits

use bullet_lib::{
    game::{
        inputs::{Chess768, ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::{
            DirectSequentialDataLoader,
            sfbinpack::{MoveType, PieceType, SfBinpackLoader, TrainingDataEntry},
        },
    },
};

const QA: i16 = 255;
const QB: i16 = 64;
const SCALE: f32 = 400.0;
const NUM_OUTPUT_BUCKETS: usize = 8;

#[rustfmt::skip]
const STAGE2_BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];
const STAGE2_INPUT_BUCKETS: usize = get_num_buckets(&STAGE2_BUCKET_LAYOUT);

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn sf_filter(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn make_schedule(net_id: String, default_sb: usize) -> TrainingSchedule<lr::CosineDecayLR, wdl::ConstantWDL> {
    let superbatches: usize = env_or("SUPERBATCHES", default_sb);
    let bps: usize = env_or("BPS", 6104);
    let batch_size: usize = env_or("BATCH_SIZE", 16_384);
    let start_sb: usize = env_or("START_SB", 1);
    let save_rate: usize = env_or("SAVE_RATE", 20);
    let wdl_value: f32 = env_or("WDL", 0.4);
    let initial_lr: f32 = env_or("LR_START", 0.001);
    let final_lr: f32 = env_or("LR_END", 0.00001);

    TrainingSchedule {
        net_id,
        eval_scale: SCALE,
        steps: TrainingSteps {
            batch_size,
            batches_per_superbatch: bps,
            start_superbatch: start_sb,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_value },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: superbatches,
        },
        save_rate,
    }
}

fn make_settings(output_dir: &'static str) -> LocalSettings<'static> {
    let threads: usize = env_or("THREADS", 4);
    LocalSettings {
        threads,
        test_set: None,
        output_directory: output_dir,
        batch_queue_size: 64,
    }
}

fn run_stage1() {
    let hl_size: usize = env_or("HIDDEN_SIZE", 256);
    let net_id: String = env_or("NET_ID", "chess_numba_s1".to_string());
    let output_dir: &'static str = Box::leak(env_or("OUTPUT_DIR", "checkpoints".to_string()).into_boxed_str());

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", 768, hl_size);
            let l1 = builder.new_affine("l1", 2 * hl_size, NUM_OUTPUT_BUCKETS);
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden).select(output_buckets)
        });

    if let Ok(path) = std::env::var("RESUME") {
        if !path.is_empty() {
            println!("Resuming Stage 1 from {path}");
            trainer.load_from_checkpoint(&path);
        }
    }

    if let Ok(fp) = std::env::var("PARITY_FENS") {
        if !fp.is_empty() {
            let txt = std::fs::read_to_string(&fp).expect("Failed to read PARITY_FENS");
            for (i, line) in txt.lines().enumerate() {
                let fen = line.split(|c| c == ';' || c == '\t').next().unwrap_or("").trim();
                if fen.is_empty() || fen.starts_with('#') {
                    continue;
                }
                let raw = trainer.eval_raw_output(fen);
                println!("PARITY\t{i}\t{:.2}\t{fen}", raw[0] * SCALE);
            }
            return;
        }
    }

    let schedule = make_schedule(net_id, 200);
    let settings = make_settings(output_dir);
    let data_format = env_or("DATA_FORMAT", "sfbinpack".to_string());
    let data_path = std::env::var("DATA_PATH").expect("Set DATA_PATH to .binpack or .bin file(s)");
    let buffer_mb: usize = env_or("BUFFER_MB", 1024);
    let threads: usize = env_or("THREADS", 4);

    if data_format == "bullet" {
        let paths: Vec<String> = data_path.split(',').map(|s| s.trim().to_string()).collect();
        let refs: Vec<&str> = paths.iter().map(|s| s.as_str()).collect();
        let loader = DirectSequentialDataLoader::new(&refs);
        trainer.run(&schedule, &settings, &loader);
    } else {
        let loader = SfBinpackLoader::new(&data_path, buffer_mb, threads, sf_filter);
        trainer.run(&schedule, &settings, &loader);
    }
}

fn run_stage2() {
    let hl_size: usize = env_or("HIDDEN_SIZE", 512);
    let net_id: String = env_or("NET_ID", "chess_numba_s2".to_string());
    let output_dir: &'static str = Box::leak(env_or("OUTPUT_DIR", "checkpoints".to_string()).into_boxed_str());

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(STAGE2_BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(STAGE2_INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(hl_size, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * STAGE2_INPUT_BUCKETS, hl_size);
            l0.weights = l0.weights + l0f.repeat(STAGE2_INPUT_BUCKETS);
            let l1 = builder.new_affine("l1", 2 * hl_size, NUM_OUTPUT_BUCKETS);
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden).select(output_buckets)
        });

    let stricter = AdamWParams {
        max_weight: 0.99,
        min_weight: -0.99,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", stricter);
    trainer.optimiser.set_params_for_weight("l0f", stricter);

    if let Ok(path) = std::env::var("RESUME") {
        if !path.is_empty() {
            println!("Resuming Stage 2 from {path}");
            trainer.load_from_checkpoint(&path);
        }
    }

    if let Ok(fp) = std::env::var("PARITY_FENS") {
        if !fp.is_empty() {
            let txt = std::fs::read_to_string(&fp).expect("Failed to read PARITY_FENS");
            for (i, line) in txt.lines().enumerate() {
                let fen = line.split(|c| c == ';' || c == '\t').next().unwrap_or("").trim();
                if fen.is_empty() || fen.starts_with('#') {
                    continue;
                }
                let raw = trainer.eval_raw_output(fen);
                println!("PARITY\t{i}\t{:.2}\t{fen}", raw[0] * SCALE);
            }
            return;
        }
    }

    let schedule = make_schedule(net_id, 400);
    let settings = make_settings(output_dir);
    let data_format = env_or("DATA_FORMAT", "sfbinpack".to_string());
    let data_path = std::env::var("DATA_PATH").expect("Set DATA_PATH to .binpack or .bin file(s)");
    let buffer_mb: usize = env_or("BUFFER_MB", 1024);
    let threads: usize = env_or("THREADS", 4);

    if data_format == "bullet" {
        let paths: Vec<String> = data_path.split(',').map(|s| s.trim().to_string()).collect();
        let refs: Vec<&str> = paths.iter().map(|s| s.as_str()).collect();
        let loader = DirectSequentialDataLoader::new(&refs);
        trainer.run(&schedule, &settings, &loader);
    } else {
        let loader = SfBinpackLoader::new(&data_path, buffer_mb, threads, sf_filter);
        trainer.run(&schedule, &settings, &loader);
    }
}

fn main() {
    let stage: usize = env_or("STAGE", 1);
    match stage {
        1 => run_stage1(),
        2 => run_stage2(),
        other => panic!("Unsupported STAGE={other}; expected 1 or 2"),
    }
}
