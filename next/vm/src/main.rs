use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use unigame_vm::compiler::CompiledRule;
use unigame_vm::machine::{legal_actions, new_episode, observe_state, step};
use unigame_vm::scheduler::HeterogeneousVmScheduler;
use unigame_vm::server::{discover_external_games, format_action_human, run_debugger_server};
use unigame_vm::simd_ops::FastRng;
use unigame_vm::tokenizer::{
    encode_episode_observation, SymmetryPermuter, TokenHistoryStep, DEFAULT_MAX_SEQ_LEN,
};
use unigame_vm::ts_frontend::{compile_ts_file, locate_workspace_root};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match cmd {
        "check-ts" => {
            let target = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("games"));
            if let Err(e) = check_ts_programs(&target) {
                eprintln!("check-ts error:\n{}", e);
                std::process::exit(1);
            }
        }

        "bench" => {
            let mut rule_filter = "all".to_string();
            let mut episodes: u32 = 8192;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--rule" if i + 1 < args.len() => {
                        rule_filter = args[i + 1].clone();
                        i += 2;
                    }
                    "--episodes" if i + 1 < args.len() => {
                        episodes = args[i + 1].parse().unwrap_or(8192);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            if let Err(e) = run_cli_bench(&rule_filter, episodes) {
                eprintln!("bench error: {}", e);
                std::process::exit(1);
            }
        }

        "inspect" => {
            let mut rule_name = "first".to_string();
            let mut seed: u64 = 42;
            let mut max_print_steps: usize = 12;
            let mut show_tokens = false;
            let mut max_seq_len: Option<usize> = Some(DEFAULT_MAX_SEQ_LEN);
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--rule" if i + 1 < args.len() => {
                        rule_name = args[i + 1].clone();
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        seed = args[i + 1].parse().unwrap_or(42);
                        i += 2;
                    }
                    "--steps" if i + 1 < args.len() => {
                        max_print_steps = args[i + 1].parse().unwrap_or(12);
                        i += 2;
                    }
                    "--tokens" => {
                        show_tokens = true;
                        i += 1;
                    }
                    "--max-seq-len" if i + 1 < args.len() => {
                        let raw = &args[i + 1];
                        max_seq_len = if raw == "none" || raw == "0" {
                            None
                        } else {
                            Some(raw.parse().unwrap_or(DEFAULT_MAX_SEQ_LEN))
                        };
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            if let Err(e) = run_cli_inspect(&rule_name, seed, max_print_steps, show_tokens, max_seq_len) {
                eprintln!("inspect error: {}", e);
                std::process::exit(1);
            }
        }

        "serve" => {
            let mut host = "127.0.0.1".to_string();
            let mut port: u16 = 8765;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => {
                        host = args[i + 1].clone();
                        i += 2;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(8765);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            if let Err(e) = run_debugger_server(&host, port) {
                eprintln!("serve error: {}", e);
                std::process::exit(1);
            }
        }

        _ => {
            println!("UniGame-VM v1.0.0 (Frozen ISA): Pure 7-Block RISC + 3 Set-Solver VPU Game VM + |V|=1024 Pure-Integer Tokenizer");
            println!("Usage:");
            println!("  unigame-vm check-ts [games_dir|file.ts]    Compile & verify external TypeScript programs");
            println!("  unigame-vm bench [--rule all|key|file.ts] [--episodes 16384]");
            println!("  unigame-vm inspect [--rule key|file.ts] [--seed 42] [--steps 12] [--tokens] [--max-seq-len 2048|none]");
            println!("  unigame-vm serve [--host 127.0.0.1] [--port 8765]");
        }
    }
}

fn load_programs_by_arg(arg: &str) -> Result<Vec<(String, CompiledRule)>, String> {
    if Path::new(arg).is_file() {
        let compiled = compile_ts_file(Path::new(arg))?;
        return Ok(vec![(arg.to_string(), compiled)]);
    }
    let ws_root = locate_workspace_root(None);
    let candidate = ws_root.join("games").join(format!("{}.ts", arg));
    if candidate.is_file() {
        return Ok(vec![(arg.to_string(), compile_ts_file(&candidate)?)]);
    }
    if arg == "all" || arg == "first" {
        let discovered = discover_external_games(&ws_root)?;
        if discovered.is_empty() {
            return Err(format!("No .ts files found in {}/games", ws_root.display()));
        }
        let mut items: Vec<(String, CompiledRule)> =
            discovered.into_iter().map(|(k, _, c)| (k, c)).collect();
        if arg == "first" {
            items.truncate(1);
        }
        return Ok(items);
    }
    Err(format!(
        "Program '{}' not found as a file path or under {}/games/{}.ts",
        arg,
        ws_root.display(),
        arg
    ))
}

fn check_ts_programs(target: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    if target.is_file() {
        files.push(target.to_path_buf());
    } else {
        for entry in fs::read_dir(target).map_err(|e| format!("{}: {}", target.display(), e))? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name.ends_with(".ts") && !name.ends_with(".d.ts") {
                    files.push(path);
                }
            }
        }
        files.sort();
    }

    if files.is_empty() {
        return Err(format!("No .ts files found in {}", target.display()));
    }

    for path in files {
        let t0 = Instant::now();
        let compiled = compile_ts_file(&path)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rep = compiled.report();
        println!(
            "[TS -> 5-Primitive IR OK in {:.2}ms] {} -> {} ({} seats, {} card types, {} cards, {} blocks, {} IR tokens | Money: {})",
            ms,
            path.display(),
            rep.title,
            rep.num_seats,
            rep.num_types,
            rep.total_cards,
            compiled.spec.blocks.len(),
            rep.canonical_token_len,
            rep.money_mode_summary
        );
    }
    Ok(())
}

fn run_cli_bench(rule_filter: &str, episodes: u32) -> Result<(), String> {
    let sched = HeterogeneousVmScheduler::discover();
    let inv = sched.inventory();
    println!("=========================================================================");
    println!(
        "Hardware Inventory: CPU {} Threads [{}] | Physical GPUs: {}",
        inv.cpu_threads,
        inv.cpu_simd,
        inv.gpus.len()
    );
    for g in &inv.gpus {
        println!(
            "  - GPU #{}: {} | Backend: {} | Type: {} (vendor=0x{:04x}, dev=0x{:04x})",
            g.index, g.name, g.backend, g.device_type, g.vendor, g.device_id
        );
    }
    println!("=========================================================================");

    let rules = load_programs_by_arg(rule_filter)?;
    for (key, rule) in rules {
        let rep = sched.benchmark_suite(&rule, episodes);
        println!("\n>>> Program [{}]: {}", key, rep.rule_title);
        println!(
            "{:<48} | {:>12} | {:>14} | {:>9}",
            "Backend", "Episodes/s", "Steps/s", "Time(ms)"
        );
        println!("{}", "-".repeat(92));
        for r in &rep.records {
            let mark = if r.backend_label == rep.selected_optimal_backend {
                " ★"
            } else {
                ""
            };
            println!(
                "{:<48} | {:>12.0} | {:>14.0} | {:>9.2}{}",
                r.backend_label, r.episodes_per_sec, r.steps_per_sec, r.elapsed_ms, mark
            );
            if r.device_shares.len() > 1 {
                let share_str: Vec<String> = r
                    .device_shares
                    .iter()
                    .map(|(n, c)| format!("{}: {} eps", n, c))
                    .collect();
                println!("    Shares -> {}", share_str.join(" | "));
            }
        }
        println!(
            "Selected Optimal Backend: {} ({:.2}M steps/s, {:.2}x vs 1-Thread)",
            rep.selected_optimal_backend,
            rep.optimal_steps_per_sec / 1e6,
            rep.speedup_vs_single_core
        );
    }
    Ok(())
}

fn run_cli_inspect(
    rule_arg: &str,
    seed: u64,
    max_steps: usize,
    show_tokens: bool,
    max_seq_len: Option<usize>,
) -> Result<(), String> {
    let rules = load_programs_by_arg(rule_arg)?;
    let (_, rule) = &rules[0];
    let mut st = new_episode(rule, seed);
    let perm = SymmetryPermuter::from_seed(rule, seed, true);
    let mut tok_hist: Vec<TokenHistoryStep> = Vec::new();
    let mut rng = FastRng::from_seed(seed ^ 0x1357_9BDF);
    let mut acts = Vec::new();

    println!("=== Inspecting: {} (seed={}) ===", rule.spec.title, seed);
    for step_i in 0..max_steps {
        if st.is_terminal() {
            break;
        }
        let obs = observe_state(rule, &st, Some(st.current_seat));
        legal_actions(rule, &st, &mut acts);
        println!(
            "[Step {}] Block @{} | Seat {} (Mode {:?}, Private={}, Money={}, Legal={}, Conservation={})",
            step_i,
            obs.block_id,
            st.current_seat,
            st.pending_mode,
            obs.seats[st.current_seat as usize].hand_count,
            obs.money_balance[st.current_seat as usize],
            acts.len(),
            obs.conservation_ok
        );
        let pick = rng.next_bounded(acts.len());
        let chosen = acts[pick];
        if show_tokens {
            let enc = encode_episode_observation(
                rule,
                &st,
                &tok_hist,
                &acts,
                Some(st.current_seat),
                &perm,
                max_seq_len,
            );
            let tail_len = enc.sequence_tokens.len().min(20);
            let tail_slice = &enc.sequence_tokens[(enc.sequence_tokens.len() - tail_len)..];
            println!(
                "   [Model Tokens |V|={}, max_len={:?}] total={} (prefix={}, hist={}, decision={}, trunc_steps={}) | tail_u16={:?} | act_u16={:?}",
                enc.vocab_size,
                enc.max_seq_len,
                enc.total_seq_len,
                enc.static_prefix_len,
                enc.history_section_len,
                enc.decision_frame_len,
                enc.truncated_history_steps,
                tail_slice,
                enc.legal_action_tokens[pick]
            );
        }
        println!("   -> Action #{}: {}", pick, format_action_human(rule, &chosen));
        tok_hist.push(TokenHistoryStep::record_before_step(rule, &st, chosen));
        let _ = step(rule, &mut st, chosen);
    }
    Ok(())
}
