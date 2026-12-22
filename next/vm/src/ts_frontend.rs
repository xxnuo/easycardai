//! Zero-Hidden-Code Pure-Rust Multi-File TypeScript (`.ts`) Compiler & Sandboxed ES Module Loader.
//!
//! Architecture:
//! - **Zero embedded game or SDK code**: This module knows NOTHING about cards, decks, or game flows.
//!   All core primitives (`stdlib/core.ts`), standard library builders (`stdlib/*.ts`), and games (`games/*.ts`)
//!   live transparently as external `.ts` source files on disk.
//! - **`Oxc` (`oxc_parser` + `oxc_semantic` + `oxc_transformer` + `oxc_codegen`)**: Parses full TypeScript
//!   syntax, verifies relative-only module specifiers, and strips TypeScript type annotations down to
//!   standard ECMAScript Modules (`import` / `export`).
//! - **`Boa` (`boa_engine::Module` + `SandboxedTsModuleLoader`)**: Links and evaluates multi-file ES Modules
//!   inside a strict workspace directory jail (`workspace_root`), extracts `export default`, and deserializes
//!   into `RuleSpec` (`#[serde(deny_unknown_fields)]`) for Pass 1..3 compilation.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;

use boa_engine::module::{ModuleLoader, ModuleRequest, Referrer};
use boa_engine::{js_string, Context, JsNativeError, JsResult, Module, Source as BoaSource};
use oxc_allocator::Allocator;
use oxc_ast::ast::Statement;
use oxc_codegen::Codegen;
use oxc_parser::Source as OxcSource;
use oxc_semantic::SemanticBuilder;
use oxc_span::SourceType;
use oxc_transformer::{TransformOptions, Transformer};

use crate::compiler::CompiledRule;
use crate::ir::RuleSpec;

/// Normalizes lexical `.` and `..` components without requiring the target file to exist yet.
fn normalize_lexical_path(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Locates the VM workspace root directory (containing `stdlib/`) from an explicit hint, file path, or CWD.
pub fn locate_workspace_root(hint: Option<&Path>) -> PathBuf {
    if let Some(h) = hint {
        let base = if h.is_file() {
            h.parent().unwrap_or(h)
        } else {
            h
        };
        let abs = fs::canonicalize(base).unwrap_or_else(|_| normalize_lexical_path(base));
        for anc in abs.ancestors() {
            if anc.join("stdlib").is_dir() {
                return anc.to_path_buf();
            }
        }
        return abs;
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("stdlib").is_dir() {
                return anc.to_path_buf();
            }
            if anc.join("next/vm/stdlib").is_dir() {
                return anc.join("next/vm");
            }
        }
        if let Ok(canon) = fs::canonicalize(&cwd) {
            return canon;
        }
        return cwd;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Verifies that a module specifier is strictly relative (`./` or `../`) and resolves it inside `workspace_root`.
fn resolve_ts_import_jailed(
    workspace_root: &Path,
    referrer_file: &Path,
    specifier: &str,
) -> Result<PathBuf, String> {
    if !(specifier.starts_with("./") || specifier.starts_with("../")) {
        return Err(format!(
            "TypeScript Sandbox Error: external/bare import '{}' is forbidden (only relative './' or '../' imports within workspace are allowed)",
            specifier
        ));
    }

    let ref_dir = referrer_file.parent().ok_or_else(|| {
        format!(
            "Cannot determine parent directory of referrer {}",
            referrer_file.display()
        )
    })?;
    let raw_join = normalize_lexical_path(&ref_dir.join(specifier));

    let candidates = [
        raw_join.clone(),
        raw_join.with_extension("ts"),
        raw_join.join("index.ts"),
    ];

    let found = candidates
        .iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!(
                "Module not found: '{}' imported from '{}' (tried .ts and /index.ts)",
                specifier,
                referrer_file.display()
            )
        })?;

    let canon_root =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical_path(workspace_root));
    let canon_target =
        fs::canonicalize(found).map_err(|e| format!("Failed resolving {}: {}", found.display(), e))?;

    if !canon_target.starts_with(&canon_root) {
        return Err(format!(
            "TypeScript Sandbox Error: import '{}' escapes workspace root '{}'",
            specifier,
            canon_root.display()
        ));
    }

    Ok(canon_target)
}

/// Transpiles a single `.ts` source file to clean ES Module JavaScript via Oxc (preserving ESM `import`/`export`).
pub fn transpile_ts_module_to_esm_js(ts_source: &str, filename: &Path) -> Result<String, String> {
    let allocator = Allocator::default();
    let source_type = SourceType::ts();
    let display = filename.display().to_string();

    let mut parsed = OxcSource::from_str(ts_source, source_type, &allocator).parse();
    if !parsed.diagnostics.is_empty() {
        let msgs: Vec<String> = parsed.diagnostics.iter().map(|d| d.to_string()).collect();
        return Err(format!(
            "TypeScript Syntax Error in {}:\n{}",
            display,
            msgs.join("\n")
        ));
    }

    // Check every module specifier BEFORE Oxc strips type-only imports (`import type ... from "evil"`).
    for stmt in &parsed.program.body {
        let maybe_src = match stmt {
            Statement::ImportDeclaration(imp) => Some(imp.source.value.as_str().unwrap_or("")),
            Statement::ExportAllDeclaration(ea) => Some(ea.source.value.as_str().unwrap_or("")),
            Statement::ExportFromDeclaration(ef) => Some(ef.source.value.as_str().unwrap_or("")),
            _ => None,
        };
        if let Some(spec) = maybe_src {
            if !(spec.starts_with("./") || spec.starts_with("../")) {
                return Err(format!(
                    "TypeScript Sandbox Error in {}: external import '{}' is forbidden (only relative './' or '../' imports are allowed)",
                    display, spec
                ));
            }
        }
    }

    let sem_ret = SemanticBuilder::new()
        .with_check_syntax_error(true)
        .build(&parsed.program);
    if !sem_ret.diagnostics.is_empty() {
        let msgs: Vec<String> = sem_ret.diagnostics.iter().map(|d| d.to_string()).collect();
        return Err(format!(
            "TypeScript Semantic Error in {}:\n{}",
            display,
            msgs.join("\n")
        ));
    }

    let scoping = sem_ret.semantic.into_scoping();
    let tx_opts = TransformOptions::default();
    let tx_ret = Transformer::new(&allocator, filename, &tx_opts)
        .build_with_scoping(scoping, &mut parsed.program);
    if !tx_ret.diagnostics.is_empty() {
        let msgs: Vec<String> = tx_ret.diagnostics.iter().map(|d| d.to_string()).collect();
        return Err(format!(
            "TypeScript Transform Error in {}:\n{}",
            display,
            msgs.join("\n")
        ));
    }

    Ok(Codegen::new().build(&parsed.program).code)
}

/// Sandboxed multi-file TypeScript ES Module loader backed by `Oxc` type-stripping + workspace root jail.
struct SandboxedTsModuleLoader {
    workspace_root: PathBuf,
    cache: RefCell<HashMap<PathBuf, Module>>,
}

impl SandboxedTsModuleLoader {
    fn new(workspace_root: PathBuf) -> Self {
        Self {
            workspace_root,
            cache: RefCell::new(HashMap::new()),
        }
    }
}

impl ModuleLoader for SandboxedTsModuleLoader {
    fn load_imported_module(
        self: Rc<Self>,
        referrer: Referrer,
        request: ModuleRequest,
        context: &RefCell<&mut Context>,
    ) -> impl Future<Output = JsResult<Module>> {
        let result = (|| -> JsResult<Module> {
            let spec = request.specifier().to_std_string_escaped();
            let ref_path = referrer.path().ok_or_else(|| {
                JsNativeError::typ().with_message(format!(
                    "Missing referrer path while resolving '{}'",
                    spec
                ))
            })?;

            let target_path = resolve_ts_import_jailed(&self.workspace_root, ref_path, &spec)
                .map_err(|msg| JsNativeError::typ().with_message(msg))?;

            if let Some(cached) = self.cache.borrow().get(&target_path).cloned() {
                return Ok(cached);
            }

            let ts_src = fs::read_to_string(&target_path).map_err(|e| {
                JsNativeError::typ().with_message(format!(
                    "Failed reading {}: {}",
                    target_path.display(),
                    e
                ))
            })?;
            let esm_js = transpile_ts_module_to_esm_js(&ts_src, &target_path)
                .map_err(|msg| JsNativeError::syntax().with_message(msg))?;

            let module = {
                let mut ctx = context.borrow_mut();
                let boa_src = BoaSource::from_bytes(esm_js.as_bytes()).with_path(&target_path);
                Module::parse(boa_src, None, &mut ctx)?
            };

            self.cache
                .borrow_mut()
                .insert(target_path, module.clone());
            Ok(module)
        })();

        async move { result }
    }
}

/// Evaluates a TypeScript module string (resolved relative to `virtual_entry_path` inside `workspace_root`)
/// into a strictly validated `RuleSpec`.
pub fn eval_ts_source_to_rule_spec(
    ts_source: &str,
    virtual_entry_path: &Path,
    workspace_root: &Path,
) -> Result<RuleSpec, String> {
    let trimmed = ts_source.trim();
    if trimmed.starts_with('{') {
        return serde_json::from_str::<RuleSpec>(trimmed)
            .map_err(|e| format!("Raw IR JSON validation error: {}", e));
    }

    let esm_js = transpile_ts_module_to_esm_js(ts_source, virtual_entry_path)?;
    let loader = Rc::new(SandboxedTsModuleLoader::new(workspace_root.to_path_buf()));

    let mut ctx = Context::builder()
        .module_loader(loader)
        .build()
        .map_err(|e| format!("Failed initializing Boa context: {}", e))?;

    let boa_src = BoaSource::from_bytes(esm_js.as_bytes()).with_path(virtual_entry_path);
    let entry_mod = Module::parse(boa_src, None, &mut ctx).map_err(|e| {
        format!(
            "ES Module Parse Error in {}: {}",
            virtual_entry_path.display(),
            e
        )
    })?;

    entry_mod
        .load_link_evaluate(&mut ctx)
        .await_blocking(&mut ctx)
        .map_err(|e| {
            format!(
                "TypeScript Module Evaluation Error in {}: {}",
                virtual_entry_path.display(),
                e
            )
        })?;

    let default_val = entry_mod
        .get_value(js_string!("default"), &mut ctx)
        .map_err(|e| {
            format!(
                "Missing `export default` in {}: {}",
                virtual_entry_path.display(),
                e
            )
        })?;

    if default_val.is_undefined() || default_val.is_null() {
        return Err(format!(
            "Module {} did not `export default` a valid VM program specification",
            virtual_entry_path.display()
        ));
    }

    // Serialize `default_val` via built-in `JSON.stringify(default_val)` inside `ctx`
    let json_obj = ctx
        .global_object()
        .get(js_string!("JSON"), &mut ctx)
        .map_err(|e| e.to_string())?;
    let stringify_fn = json_obj
        .as_object()
        .and_then(|o| o.get(js_string!("stringify"), &mut ctx).ok())
        .and_then(|v| v.as_callable())
        .ok_or_else(|| "Missing JSON.stringify".to_string())?;

    let json_val = stringify_fn
        .call(&json_obj, std::slice::from_ref(&default_val), &mut ctx)
        .map_err(|e| format!("Failed serializing exported specification: {}", e))?;
    let json_str = json_val
        .as_string()
        .ok_or_else(|| "Exported default value is not JSON-serializable".to_string())?
        .to_std_string_escaped();

    serde_json::from_str::<RuleSpec>(&json_str).map_err(|e| {
        format!(
            "VM IR Schema Constraint Error in {}: {}",
            virtual_entry_path.display(),
            e
        )
    })
}

/// Compiles a `.ts` file from disk into a fully verified `CompiledRule` (`Pass 1..3`).
pub fn compile_ts_file(path: &Path) -> Result<CompiledRule, String> {
    let abs_path = fs::canonicalize(path)
        .map_err(|e| format!("Failed locating {}: {}", path.display(), e))?;
    let ws_root = locate_workspace_root(Some(&abs_path));
    let src = fs::read_to_string(&abs_path)
        .map_err(|e| format!("Failed reading {}: {}", abs_path.display(), e))?;
    let spec = eval_ts_source_to_rule_spec(&src, &abs_path, &ws_root)?;
    CompiledRule::compile(spec)
}

/// Compiles an in-memory `.ts` (or raw IR JSON) string resolved as `games/<virtual_name>` inside `workspace_root`.
pub fn compile_rule_source(ts_or_json: &str, virtual_name: &str) -> Result<CompiledRule, String> {
    let ws_root = locate_workspace_root(None);
    let base_games_dir = if ws_root.join("games").is_dir() {
        ws_root.join("games")
    } else {
        ws_root.clone()
    };
    let fname = Path::new(virtual_name)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("live_editor.ts");
    let virtual_path = base_games_dir.join(fname);
    let spec = eval_ts_source_to_rule_spec(ts_or_json, &virtual_path, &ws_root)?;
    CompiledRule::compile(spec)
}
