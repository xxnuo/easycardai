use std::fs;
use std::path::{Path, PathBuf};

use unicard_vm::compiler::CompiledRule;
use unicard_vm::ir::RuleSpec;
use unicard_vm::machine::{legal_actions, new_episode, observe_state, step};
use unicard_vm::presets::all_builtin_rule_specs;
use unicard_vm::scheduler::HeterogeneousVmScheduler;
use unicard_vm::server::{format_action_human, run_debugger_server};
use unicard_vm::simd_ops::FastRng;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match cmd {
        "export-rules" => {
            let out_dir = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("rules"));
            if let Err(e) = export_and_verify_rules(&out_dir) {
                eprintln!("export-rules error: {}", e);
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
            let mut rule_name = "doudizhu_54".to_string();
            let mut seed: u64 = 42;
            let mut max_print_steps: usize = 12;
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
                    _ => i += 1,
                }
            }
            if let Err(e) = run_cli_inspect(&rule_name, seed, max_print_steps) {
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
            println!("UniCard-VM: Zero-Prior Heterogeneous Card Game Virtual Machine");
            println!("Usage:");
            println!("  unicard-vm export-rules [dir]              Export declarative JSON rule files & verify reload");
            println!("  unicard-vm bench [--rule all|key|file.json] [--episodes 8192]");
            println!("  unicard-vm inspect [--rule key|file.json] [--seed 42] [--steps 12]");
            println!("  unicard-vm serve [--host 127.0.0.1] [--port 8765]");
        }
    }
}

fn load_rules_by_arg(arg: &str) -> Result<Vec<(String, CompiledRule)>, String> {
    let builtins = all_builtin_rule_specs();
    if arg == "all" {
        let mut list = Vec::new();
        for (k, spec) in builtins {
            list.push((k.to_string(), CompiledRule::compile(spec)?));
        }
        return Ok(list);
    }
    if let Some((k, spec)) = builtins.into_iter().find(|(k, _)| *k == arg) {
        return Ok(vec![(k.to_string(), CompiledRule::compile(spec)?)]);
    }
    let text = fs::read_to_string(arg).map_err(|e| format!("Failed reading {}: {}", arg, e))?;
    let spec: RuleSpec =
        serde_json::from_str(&text).map_err(|e| format!("Invalid RuleSpec JSON: {}", e))?;
    Ok(vec![(arg.to_string(), CompiledRule::compile(spec)?)])
}

fn export_and_verify_rules(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    for (key, spec) in all_builtin_rule_specs() {
        let path = out_dir.join(format!("{}.json", key));
        let json = serde_json::to_string_pretty(&spec).map_err(|e| e.to_string())?;
        fs::write(&path, json).map_err(|e| e.to_string())?;

        // Reload purely from JSON file and compile to guarantee zero-code rule portability!
        let reloaded_txt = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let reloaded_spec: RuleSpec =
            serde_json::from_str(&reloaded_txt).map_err(|e| e.to_string())?;
        let compiled = CompiledRule::compile(reloaded_spec)?;
        println!(
            "[OK] Exported & verified {} -> {} ({} seats, {} types, {} cards, {} IR tokens)",
            key,
            path.display(),
            compiled.spec.num_seats,
            compiled.num_types,
            compiled.total_cards,
            compiled.canonical_ir_tokens.len()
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

    let rules = load_rules_by_arg(rule_filter)?;
    for (key, rule) in rules {
        let rep = sched.benchmark_suite(&rule, episodes);
        println!("\n>>> Rule [{}]: {}", key, rep.rule_title);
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

fn run_cli_inspect(rule_arg: &str, seed: u64, max_steps: usize) -> Result<(), String> {
    let rules = load_rules_by_arg(rule_arg)?;
    let (_, rule) = &rules[0];
    let mut st = new_episode(rule, seed);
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
            "[Step {}] Seat {} (Mode {:?}, Hand={}, Legal={}, Conservation={})",
            step_i,
            st.current_seat,
            st.pending_mode,
            obs.seats[st.current_seat as usize].hand_count,
            acts.len(),
            obs.conservation_ok
        );
        let pick = rng.next_bounded(acts.len());
        let chosen = acts[pick];
        println!("   -> Action #{}: {}", pick, format_action_human(rule, &chosen));
        let _ = step(rule, &mut st, chosen);
    }
    Ok(())
}
