//! Built-in Zero-Dependency HTTP Visual Debugger, 5-Primitive IR & Basic-Block Inspector,
//! Reverse Physical Card Parser (`/api/parse_cards`), and Heterogeneous Benchmark Server.
//!
//! Zero built-in game presets: dynamically scans external `games/*.ts` and `stdlib/*.ts` from disk.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::compiler::{CompiledRule, RuleCompileReport};
use crate::machine::{
    legal_actions, new_episode_with_balances, observe_state, resample_hidden_for_observer, step,
    PlayerObservation,
};
use crate::pattern::parse_played_cards;
use crate::scheduler::{HardwareInventory, HeterogeneousVmScheduler};
use crate::simd_ops::FastRng;
use crate::state::{ActionOp, VmAction, VmState};
use crate::tokenizer::{
    encode_episode_observation, EncodedModelInput, SymmetryPermuter, TokenHistoryStep,
    DEFAULT_MAX_SEQ_LEN,
};
use crate::ts_frontend::{compile_rule_source, compile_ts_file, locate_workspace_root};

const DEBUGGER_HTML: &str = include_str!("../ui/debugger.html");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FormattedActionItem {
    pub index: usize,
    pub actor: u8,
    pub target_seat: i8,
    pub param: i16,
    pub total_cards: u8,
    pub kind: ActionOp,
    pub tier: u8,
    pub macro_bucket: u8,
    pub label: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventLogEntry {
    pub step: u16,
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InspectorSnapshot {
    pub compile_report: RuleCompileReport,
    pub observation: PlayerObservation,
    pub legal_actions: Vec<FormattedActionItem>,
    pub events: Vec<EventLogEntry>,
    pub undo_depth: usize,
    pub model_tokens: EncodedModelInput,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetEntry {
    pub key: String,
    pub title: String,
    pub num_seats: u8,
    pub num_blocks: usize,
    pub total_cards: u16,
    pub gpu_compatible: bool,
    pub spec_json: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StdlibFileEntry {
    pub filename: String,
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetsResponse {
    pub hardware: HardwareInventory,
    pub presets: Vec<PresetEntry>,
    pub stdlib_files: Vec<StdlibFileEntry>,
}

#[derive(Clone, Debug, Deserialize)]
struct InitReq {
    preset_key: Option<String>,
    custom_spec_json: Option<String>,
    #[serde(default)]
    custom_balances: Option<Vec<i64>>,
    seed: u64,
    observer_seat: Option<u8>,
}

#[derive(Clone, Debug, Deserialize)]
struct ObserveReq {
    observer_seat: Option<u8>,
}

#[derive(Clone, Debug, Deserialize)]
struct StepReq {
    action_index: usize,
    observer_seat: Option<u8>,
}

#[derive(Clone, Debug, Deserialize)]
struct AutoStepReq {
    count: usize,
    observer_seat: Option<u8>,
}

#[derive(Clone, Debug, Deserialize)]
struct ResampleReq {
    seat: u8,
}

#[derive(Clone, Debug, Serialize)]
pub struct ResampleVerifyResp {
    pub locked_known_cards: usize,
    pub resampled_unknown_cards: usize,
    pub conservation_ok: bool,
    pub feasibility_respected: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct ParseCardsReq {
    cards_text: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ParseCardsResp {
    pub parsed_candidates: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct BenchReq {
    episodes: u32,
}

struct DebuggerSession {
    rule: CompiledRule,
    state: VmState,
    perm: SymmetryPermuter,
    token_history: Vec<TokenHistoryStep>,
    history: Vec<(VmState, Vec<EventLogEntry>, usize)>,
    events: Vec<EventLogEntry>,
    rng: FastRng,
}

impl DebuggerSession {
    fn new(rule: CompiledRule, seed: u64, custom_balances: Option<&[i64]>) -> Self {
        let state = new_episode_with_balances(&rule, seed, custom_balances);
        let perm = SymmetryPermuter::from_seed(&rule, seed, true);
        Self {
            rule,
            state,
            perm,
            token_history: Vec::new(),
            history: Vec::new(),
            events: Vec::new(),
            rng: FastRng::from_seed(seed ^ 0xCAFE_BABE_1234_5678),
        }
    }

    fn snapshot(&self, observer_seat: Option<u8>) -> InspectorSnapshot {
        let obs_clamped = observer_seat.filter(|&s| s < self.state.num_seats);
        let observation = observe_state(&self.rule, &self.state, obs_clamped);
        let mut acts = Vec::with_capacity(128);
        legal_actions(&self.rule, &self.state, &mut acts);
        let model_tokens = encode_episode_observation(
            &self.rule,
            &self.state,
            &self.token_history,
            &acts,
            obs_clamped,
            &self.perm,
            Some(DEFAULT_MAX_SEQ_LEN),
        );
        let formatted = acts
            .iter()
            .enumerate()
            .map(|(idx, a)| FormattedActionItem {
                index: idx,
                actor: a.actor,
                target_seat: a.target_seat,
                param: a.param,
                total_cards: a.total_cards,
                kind: a.op,
                tier: a.declared_tier,
                macro_bucket: a.macro_bucket,
                label: format_action_human(&self.rule, a),
            })
            .collect();

        InspectorSnapshot {
            compile_report: self.rule.report(),
            observation,
            legal_actions: formatted,
            events: self.events.clone(),
            undo_depth: self.history.len(),
            model_tokens,
        }
    }

    fn apply_action(&mut self, act: VmAction) {
        self.history
            .push((self.state, self.events.clone(), self.token_history.len()));
        if self.history.len() > 600 {
            self.history.remove(0);
        }
        let tok_step = TokenHistoryStep::record_before_step(&self.rule, &self.state, act);
        self.token_history.push(tok_step);
        if let Some(ev) = step(&self.rule, &mut self.state, act) {
            let cards_txt = format_card_pairs(&self.rule, &ev.moved_cards);
            let text = if cards_txt.is_empty() {
                ev.summary_pub
            } else {
                format!("{} -> [{}]", ev.summary_pub, cards_txt)
            };
            self.events.push(EventLogEntry {
                step: ev.step,
                text,
            });
        }
    }
}

pub fn discover_external_games(workspace_root: &Path) -> Result<Vec<(String, String, CompiledRule)>, String> {
    let games_dir = workspace_root.join("games");
    let mut paths = Vec::new();
    if games_dir.is_dir() {
        for entry in fs::read_dir(&games_dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.ends_with(".ts") && !name.ends_with(".d.ts") {
                    paths.push(p);
                }
            }
        }
        paths.sort();
    }
    let mut list = Vec::with_capacity(paths.len());
    for p in paths {
        let key = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("game")
            .to_string();
        let src = fs::read_to_string(&p).map_err(|e| e.to_string())?;
        let compiled = compile_ts_file(&p)?;
        list.push((key, src, compiled));
    }
    Ok(list)
}

pub fn discover_stdlib_sources(workspace_root: &Path) -> Vec<StdlibFileEntry> {
    let stdlib_dir = workspace_root.join("stdlib");
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(&stdlib_dir) {
        let mut paths: Vec<_> = rd
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".ts"))
            })
            .collect();
        paths.sort();
        for p in paths {
            if let (Some(fname), Ok(source)) = (p.file_name().and_then(|n| n.to_str()), fs::read_to_string(&p)) {
                out.push(StdlibFileEntry {
                    filename: format!("stdlib/{}", fname),
                    source,
                });
            }
        }
    }
    out
}

pub fn format_card_pairs(rule: &CompiledRule, pairs: &[(u8, u8)]) -> String {
    let mut parts = Vec::new();
    for &(tid, cnt) in pairs {
        if cnt == 0 {
            continue;
        }
        let lbl = rule
            .spec
            .cards
            .get(tid as usize)
            .map(|c| c.label.as_str())
            .unwrap_or("?");
        for _ in 0..cnt {
            parts.push(lbl.to_string());
        }
    }
    parts.join(" ")
}

pub fn format_action_human(rule: &CompiledRule, a: &VmAction) -> String {
    let cards = format_card_pairs(rule, &a.pairs[..(a.num_pairs as usize)]);
    let tgt_suffix = if a.target_seat >= 0 {
        format!(" -> Seat {}", a.target_seat)
    } else {
        String::new()
    };
    match a.op {
        ActionOp::Pass => "PASS (放弃/过)".to_string(),
        ActionOp::SelectOption => {
            if a.declared_tier > 0 {
                format!("SelectOption(val={}, expose_zone=true, x{}){}", a.param, a.declared_key.max(1), tgt_suffix)
            } else {
                format!("SelectOption(val={}){}", a.param, tgt_suffix)
            }
        }
        ActionOp::TransferCards => {
            let site_tag = if a.param > 0 || a.declared_key > 0 {
                format!(" (site/param={})", a.param)
            } else {
                String::new()
            };
            if cards.is_empty() {
                format!("TransferSite(site={}){}", a.param, tgt_suffix)
            } else {
                format!("TransferCards [{}]{}{}", cards, site_tag, tgt_suffix)
            }
        }
        ActionOp::EmitSubset => {
            if a.declared_tier > 0 {
                format!(
                    "EmitSubset [Tier {}] {}{} (key={})",
                    a.declared_tier, cards, tgt_suffix, a.declared_key
                )
            } else {
                format!(
                    "EmitSubset {}{} (key={}, bucket={})",
                    cards, tgt_suffix, a.declared_key, a.macro_bucket
                )
            }
        }
        ActionOp::ExposeTuple => format!("ExposeTuple(mode={}) [{}]", a.param, cards),
        ActionOp::DeclarePartition => {
            if a.param == 0 {
                "DeclarePartition (Self)".to_string()
            } else {
                format!("DeclarePartition (Claim [{}])", cards)
            }
        }
    }
}

pub fn run_debugger_server(host: &str, port: u16) -> Result<(), String> {
    let addr = format!("{}:{}", host, port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {}: {}", addr, e))?;

    let ws_root = locate_workspace_root(None);
    let external_games = discover_external_games(&ws_root)?;
    if external_games.is_empty() {
        return Err(format!("No external .ts games found in {}/games", ws_root.display()));
    }
    let stdlib_files = discover_stdlib_sources(&ws_root);
    let scheduler = HeterogeneousVmScheduler::discover();
    let default_rule = external_games[0].2.clone();
    let session = Mutex::new(DebuggerSession::new(default_rule, 42, None));

    println!("================================================================");
    println!("  UniGame-VM v1.0.0 Pure 7-Block RISC + 3-VPU Visual Debugger:");
    println!("  Address -> http://{}", addr);
    println!(
        "  CPU: {}T ({}) | Hardware GPUs: {} | External TS Games: {}",
        scheduler.cpu_threads,
        scheduler.cpu_simd,
        scheduler.gpus.len(),
        external_games.len()
    );
    println!("================================================================");

    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            continue;
        };
        let _ = handle_http_connection(
            &mut stream,
            &scheduler,
            &external_games,
            &stdlib_files,
            &session,
        );
    }
    Ok(())
}

fn handle_http_connection(
    stream: &mut std::net::TcpStream,
    scheduler: &HeterogeneousVmScheduler,
    external_games: &[(String, String, CompiledRule)],
    stdlib_files: &[StdlibFileEntry],
    session: &Mutex<DebuggerSession>,
) -> Result<(), String> {
    let mut buf = vec![0u8; 65536];
    let mut total_read = 0usize;
    let mut header_end = None;

    loop {
        if total_read >= buf.len() {
            buf.resize(buf.len() * 2, 0);
        }
        let n = stream
            .read(&mut buf[total_read..])
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        total_read += n;
        if header_end.is_none() {
            if let Some(pos) = find_subsequence(&buf[..total_read], b"\r\n\r\n") {
                header_end = Some(pos + 4);
            }
        }
        if let Some(hend) = header_end {
            let hdr_str = String::from_utf8_lossy(&buf[..hend]);
            let content_len = parse_content_length(&hdr_str);
            if total_read >= hend + content_len {
                break;
            }
        }
    }

    if total_read == 0 {
        return Ok(());
    }
    let hend = header_end.unwrap_or(total_read);
    let header_text = String::from_utf8_lossy(&buf[..hend]);
    let first_line = header_text.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");
    let body_bytes = &buf[hend..total_read];

    match (method, path) {
        ("GET", "/") => write_http_response(
            stream,
            200,
            "text/html; charset=utf-8",
            DEBUGGER_HTML.as_bytes(),
        ),

        ("GET", "/api/presets") => {
            let presets = external_games
                .iter()
                .map(|(k, ts_src, compiled)| PresetEntry {
                    key: k.clone(),
                    title: compiled.spec.title.clone(),
                    num_seats: compiled.spec.num_seats,
                    num_blocks: compiled.spec.blocks.len(),
                    total_cards: compiled.total_cards,
                    gpu_compatible: compiled.gpu_compatible,
                    spec_json: ts_src.clone(),
                })
                .collect();
            let resp = PresetsResponse {
                hardware: scheduler.inventory(),
                presets,
                stdlib_files: stdlib_files.to_vec(),
            };
            let json = serde_json::to_vec(&resp).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/init") => {
            let req: InitReq = match serde_json::from_slice(body_bytes) {
                Ok(r) => r,
                Err(e) => {
                    let msg = format!("Bad JSON: {}", e);
                    return write_http_response(stream, 400, "text/plain; charset=utf-8", msg.as_bytes());
                }
            };
            let compiled = if let Some(custom) = req.custom_spec_json {
                match compile_rule_source(&custom, "live_editor.ts") {
                    Ok(c) => c,
                    Err(e) => {
                        return write_http_response(stream, 400, "text/plain; charset=utf-8", e.as_bytes());
                    }
                }
            } else {
                let key = req.preset_key.as_deref().unwrap_or("");
                external_games
                    .iter()
                    .find(|(k, _, _)| k == key)
                    .map(|(_, _, c)| c.clone())
                    .unwrap_or_else(|| external_games[0].2.clone())
            };
            let mut guard = session.lock().unwrap();
            *guard = DebuggerSession::new(compiled, req.seed, req.custom_balances.as_deref());
            let snap = guard.snapshot(req.observer_seat);
            let json = serde_json::to_vec(&snap).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/observe") => {
            let req: ObserveReq =
                serde_json::from_slice(body_bytes).map_err(|e| format!("Bad JSON: {}", e))?;
            let guard = session.lock().unwrap();
            let snap = guard.snapshot(req.observer_seat);
            let json = serde_json::to_vec(&snap).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/step") => {
            let req: StepReq =
                serde_json::from_slice(body_bytes).map_err(|e| format!("Bad JSON: {}", e))?;
            let mut guard = session.lock().unwrap();
            let mut acts = Vec::with_capacity(128);
            legal_actions(&guard.rule, &guard.state, &mut acts);
            if let Some(&chosen) = acts.get(req.action_index) {
                guard.apply_action(chosen);
            }
            let snap = guard.snapshot(req.observer_seat);
            let json = serde_json::to_vec(&snap).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/auto_step") => {
            let req: AutoStepReq =
                serde_json::from_slice(body_bytes).map_err(|e| format!("Bad JSON: {}", e))?;
            let mut guard = session.lock().unwrap();
            let mut acts = Vec::with_capacity(128);
            let steps = req.count.min(600);
            for _ in 0..steps {
                if guard.state.is_terminal() {
                    break;
                }
                legal_actions(&guard.rule, &guard.state, &mut acts);
                if acts.is_empty() {
                    break;
                }
                let idx = guard.rng.next_bounded(acts.len());
                let chosen = acts[idx];
                guard.apply_action(chosen);
            }
            let snap = guard.snapshot(req.observer_seat);
            let json = serde_json::to_vec(&snap).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/undo") => {
            let req: ObserveReq =
                serde_json::from_slice(body_bytes).map_err(|e| format!("Bad JSON: {}", e))?;
            let mut guard = session.lock().unwrap();
            if let Some((prev_st, prev_evs, prev_tok_len)) = guard.history.pop() {
                guard.state = prev_st;
                guard.events = prev_evs;
                guard.token_history.truncate(prev_tok_len);
            }
            let snap = guard.snapshot(req.observer_seat);
            let json = serde_json::to_vec(&snap).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/resample") => {
            let req: ResampleReq =
                serde_json::from_slice(body_bytes).map_err(|e| format!("Bad JSON: {}", e))?;
            let mut guard = session.lock().unwrap();
            let seat = req.seat.min(guard.state.num_seats.saturating_sub(1));
            let mut rng = FastRng::from_seed(guard.rng.next_u64());
            let resampled = resample_hidden_for_observer(&guard.rule, &guard.state, seat, &mut rng);

            let obs_bit = 1u16 << seat;
            let mut locked = 0usize;
            let mut unknown = 0usize;
            let mut feas_ok = true;
            for i in 0..(guard.state.num_cards as usize) {
                let orig = &guard.state.instances[i];
                let rinst = &resampled.instances[i];
                if (orig.known_mask & obs_bit) != 0 {
                    locked += 1;
                    if orig.type_id != rinst.type_id {
                        feas_ok = false;
                    }
                } else {
                    unknown += 1;
                    if (orig.public_feasible & (1u128 << rinst.type_id)) == 0 {
                        feas_ok = false;
                    }
                }
            }
            let resp = ResampleVerifyResp {
                locked_known_cards: locked,
                resampled_unknown_cards: unknown,
                conservation_ok: resampled.verify_conservation(&guard.rule.expected_type_counts),
                feasibility_respected: feas_ok,
            };
            let json = serde_json::to_vec(&resp).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/parse_cards") => {
            let req: ParseCardsReq =
                serde_json::from_slice(body_bytes).map_err(|e| format!("Bad JSON: {}", e))?;
            let guard = session.lock().unwrap();
            let mut pairs: Vec<(u8, u8)> = Vec::new();
            for tok in req.cards_text.split(|c: char| c.is_whitespace() || c == ',') {
                let tok = tok.trim();
                if tok.is_empty() {
                    continue;
                }
                if let Some(c) = guard.rule.spec.cards.iter().find(|c| c.label == tok) {
                    if let Some(p) = pairs.iter_mut().find(|p| p.0 == c.id) {
                        p.1 += 1;
                    } else {
                        pairs.push((c.id, 1));
                    }
                }
            }
            let parsed = parse_played_cards(
                &guard.rule,
                guard.state.current_seat,
                &guard.state.eff_rank,
                guard.state.wild_mask,
                None,
                &pairs,
            );
            let parsed_candidates = parsed
                .iter()
                .map(|a| format_action_human(&guard.rule, a))
                .collect();
            let json = serde_json::to_vec(&ParseCardsResp { parsed_candidates })
                .map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        ("POST", "/api/bench") => {
            let req: BenchReq =
                serde_json::from_slice(body_bytes).map_err(|e| format!("Bad JSON: {}", e))?;
            let rule_clone = {
                let guard = session.lock().unwrap();
                guard.rule.clone()
            };
            let eps = req.episodes.clamp(256, 65536);
            let report = scheduler.benchmark_suite(&rule_clone, eps);
            let json = serde_json::to_vec(&report).map_err(|e| e.to_string())?;
            write_http_response(stream, 200, "application/json", &json)
        }

        _ => write_http_response(stream, 404, "text/plain", b"Not Found"),
    }
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_content_length(headers: &str) -> usize {
    for line in headers.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-length:") {
            if let Ok(n) = rest.trim().parse::<usize>() {
                return n;
            }
        }
    }
    0
}

fn write_http_response(
    stream: &mut std::net::TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> Result<(), String> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    stream
        .write_all(hdr.as_bytes())
        .and_then(|_| stream.write_all(body))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;

    fn send_raw_req(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: &str,
    ) -> String {
        let mut client = TcpStream::connect(addr).expect("connect debugger loopback");
        let req = format!(
            "{} {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            method,
            path,
            body.len(),
            body
        );
        client.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn test_visual_debugger_http_endpoints() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server_thread = std::thread::spawn(move || {
            let ws_root = locate_workspace_root(None);
            let games = discover_external_games(&ws_root).unwrap();
            let stdlib_files = discover_stdlib_sources(&ws_root);
            let sched = HeterogeneousVmScheduler::discover();
            let rule = games[0].2.clone();
            let session = Mutex::new(DebuggerSession::new(rule, 42, None));
            for _ in 0..7 {
                let (mut stream, _) = listener.accept().unwrap();
                handle_http_connection(&mut stream, &sched, &games, &stdlib_files, &session)
                    .unwrap();
            }
        });

        let r_html = send_raw_req(addr, "GET", "/", "");
        assert!(r_html.contains("200 OK") && r_html.contains("UniGame-VM"));

        let r_presets = send_raw_req(addr, "GET", "/api/presets", "");
        assert!(
            r_presets.contains("mahjong_sichuan_108")
                && r_presets.contains("guandan_108")
                && r_presets.contains("stdlib/core.ts")
        );

        let r_init = send_raw_req(
            addr,
            "POST",
            "/api/init",
            r#"{"preset_key":"guandan_108","seed":88,"observer_seat":0}"#,
        );
        assert!(r_init.contains(r#""conservation_ok":true"#));

        let r_parse = send_raw_req(
            addr,
            "POST",
            "/api/parse_cards",
            r#"{"cards_text":"♥7 ♠7 ♣7 ♦8 ♠8"}"#,
        );
        assert!(r_parse.contains("parsed_candidates"));

        let r_step = send_raw_req(
            addr,
            "POST",
            "/api/step",
            r#"{"action_index":0,"observer_seat":0}"#,
        );
        assert!(r_step.contains(r#""undo_depth":1"#));

        let r_undo = send_raw_req(addr, "POST", "/api/undo", r#"{"observer_seat":0}"#);
        assert!(r_undo.contains(r#""undo_depth":0"#));

        let r_res = send_raw_req(addr, "POST", "/api/resample", r#"{"seat":0}"#);
        assert!(
            r_res.contains(r#""conservation_ok":true"#)
                && r_res.contains(r#""feasibility_respected":true"#)
        );

        server_thread.join().unwrap();
    }
}
