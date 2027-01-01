//! Measures the assistant on the invented book in `eval/`.
//!
//! ```text
//! cargo run --example eval -- --check
//! cargo run --example eval -- --mode today  --model qwen3:14b --out <dir>
//! cargo run --example eval -- --mode ideal  --model qwen3:14b --out <dir>
//! cargo run --example eval -- --mode search --embedding nomic-embed-text --forms documented --out <dir>
//! ```
//!
//! `today` sends what the panel sends, through `Router::chat_with`. `ideal` hands the model the files that
//! hold the answer, the conversation and a 16K context. It uses an Ollama that is already running and
//! never downloads a model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rust_assistant::actions::ToolSpec;
use rust_assistant::{build_system_prompt, rag, router, AssistantBackend, AssistantEngine, ChatMessage, EngineConfig, IndexedProject, OllamaBackend, RetrievedChunk, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const KINDS: [(&str, usize); 5] = [("chapter", 8), ("continuity", 6), ("bible", 4), ("follow_up", 6), ("tool", 6)];
const LANGS: [&str; 2] = ["es", "en"];
const TOP_K: usize = 5;
const IDEAL_CONTEXT: u32 = 16_384;
/// With fewer pieces, the right one is in the first five by chance.
const MIN_CHUNKS: usize = 35;

#[derive(Deserialize)]
struct Eval {
    tasks: Vec<Task>,
    search: Vec<Search>,
    unrelated: Vec<Unrelated>,
}

#[derive(Deserialize)]
struct Task {
    id: String,
    lang: String,
    kind: String,
    question: String,
    #[serde(default)]
    history: Vec<ChatMessage>,
    /// The files that hold the answer.
    sources: Vec<String>,
    /// Every group needs one of its words. A word ending in `*` matches its beginning.
    #[serde(default)]
    must: Vec<Vec<String>>,
    #[serde(default)]
    must_not: Vec<String>,
    tool: Option<Tool>,
}

#[derive(Deserialize)]
struct Tool {
    name: String,
    args: Value,
}

#[derive(Deserialize)]
struct Search {
    id: String,
    lang: String,
    question: String,
    file: String,
    passage: String,
}

#[derive(Deserialize)]
struct Unrelated {
    lang: String,
    question: String,
}

// ── Scoring ──────────────────────────────────────────────────────────────────

/// Lower case, no accents, and one space around each word.
fn words(text: &str) -> String {
    let flat: String = text.to_lowercase().chars().map(|c| match c {
        'á' => 'a', 'é' => 'e', 'í' => 'i', 'ó' => 'o', 'ú' | 'ü' => 'u',
        c if c.is_alphanumeric() => c,
        _ => ' ',
    }).collect();
    format!(" {} ", flat.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn holds(text: &str, fact: &str) -> bool {
    match fact.strip_suffix('*') {
        Some(start) => words(text).contains(words(start).trim_end()),
        None => words(text).contains(&words(fact)),
    }
}

/// The assistant's own language guess takes "question" for Spanish, so it cannot judge the answer.
fn in_language(text: &str, lang: &str) -> bool {
    let text = words(text);
    let count = |list: &[&str]| text.split(' ').filter(|w| list.contains(w)).count();
    let es = count(&["el", "la", "los", "las", "de", "del", "que", "en", "una", "un", "con", "se", "su", "y", "es", "por"]);
    let en = count(&["the", "of", "and", "in", "is", "her", "his", "with", "was", "to", "a", "that", "it", "he", "she"]);
    if lang == "es" { es >= en } else { en >= es }
}

/// What the assistant says besides its answer is not part of it.
fn without_thinking(text: &str) -> String {
    let mut out = text.to_string();
    while let Some(start) = out.find("<think>") {
        let end = out[start..].find("</think>").map_or(out.len(), |e| start + e + "</think>".len());
        out.replace_range(start..end, "");
    }
    out.trim().to_string()
}

/// Why the answer fails, or nothing when it passes.
fn faults(task: &Task, answer: &str, action: Option<(&str, &Value)>) -> Vec<String> {
    if let Some(tool) = &task.tool {
        let Some((name, args)) = action else { return vec!["no tool called".into()] };
        if name != tool.name {
            return vec![format!("called {name}")];
        }
        return tool.args.as_object().into_iter().flatten()
            .filter(|(k, v)| words(args[k.as_str()].as_str().unwrap_or_default()) != words(v.as_str().unwrap_or_default()))
            .map(|(k, _)| format!("wrong {k}: {}", args[k.as_str()]))
            .collect();
    }
    if let Some((name, _)) = action {
        return vec![format!("called {name} and answered nothing")];
    }
    let mut out: Vec<String> = task.must.iter().filter(|any| !any.iter().any(|f| holds(answer, f)))
        .map(|any| format!("missing: {}", any.join(" | "))).collect();
    out.extend(task.must_not.iter().filter(|f| holds(answer, f)).map(|f| format!("wrong: {f}")));
    if answer.is_empty() {
        out.push("empty answer".into());
    } else if !in_language(answer, &task.lang) {
        out.push("wrong language".into());
    }
    out
}

// ── The book ─────────────────────────────────────────────────────────────────

fn eval_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("eval")
}

fn load() -> Res<(Eval, Vec<ToolSpec>)> {
    let tools: Vec<Value> = serde_json::from_slice(&std::fs::read(eval_dir().join("tools.json"))?)?;
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    Ok((
        serde_json::from_slice(&std::fs::read(eval_dir().join("tasks.json"))?)?,
        tools.iter().map(|t| ToolSpec {
            name: text(&t["name"]),
            description: text(&t["description"]),
            params: t["params"].clone(),
            write: t["write"] == true,
            summary: text(&t["summary"]),
        }).collect(),
    ))
}

/// Every file of the book, as the app hands them to the index.
fn book(lang: &str) -> Res<Vec<(String, String)>> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, String)>) -> Res<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                walk(root, &path, out)?;
            } else {
                let name = path.strip_prefix(root)?.to_string_lossy().replace('\\', "/");
                out.push((name, std::fs::read_to_string(&path)?));
            }
        }
        Ok(())
    }
    let root = eval_dir().join(lang);
    let mut out = vec![];
    walk(&root, &root, &mut out)?;
    out.sort();
    Ok(out)
}

/// The same pieces the index makes.
fn chunks(lang: &str) -> Res<Vec<rag::Chunk>> {
    Ok(book(lang)?.iter().flat_map(|(name, text)| rag::chunk_text(name, text, 800, 200, 50)).collect())
}

fn source<'a>(book: &'a [(String, String)], name: &str) -> Option<&'a str> {
    book.iter().find(|(n, _)| n == name).map(|(_, text)| text.as_str())
}

/// What is wrong with the tasks themselves.
fn check(eval: &Eval, tools: &[ToolSpec]) -> Res<Vec<String>> {
    let mut bad = vec![];
    let offered: Vec<Value> = router::build_tools(tools);
    for (kind, n) in KINDS {
        for lang in LANGS {
            let found = eval.tasks.iter().filter(|t| t.kind == kind && t.lang == lang).count();
            if found != n / 2 { bad.push(format!("{lang}: {found} {kind} tasks, {} expected", n / 2)); }
        }
    }
    if eval.tasks.len() != 30 { bad.push(format!("{} tasks, 30 expected", eval.tasks.len())); }
    if eval.search.len() < 20 { bad.push(format!("{} search questions, 20 expected", eval.search.len())); }
    for lang in LANGS {
        let (book, pieces) = (book(lang)?, chunks(lang)?);
        if pieces.len() < MIN_CHUNKS { bad.push(format!("{lang}: the book gives {} pieces, {MIN_CHUNKS} needed", pieces.len())); }
        if !eval.unrelated.iter().any(|u| u.lang == lang) { bad.push(format!("{lang}: no unrelated question")); }
        for t in eval.tasks.iter().filter(|t| t.lang == lang) {
            let mut text = String::new();
            for s in &t.sources {
                match source(&book, s) {
                    Some(found) => text.push_str(found),
                    None => bad.push(format!("{}: no file {s}", t.id)),
                }
            }
            let asked = t.history.iter().map(|m| m.content.as_str()).chain([t.question.as_str()]).collect::<Vec<_>>().join(" ");
            for any in &t.must {
                if !any.iter().any(|f| holds(&text, f)) { bad.push(format!("{}: {any:?} is not in its files", t.id)); }
                if any.iter().any(|f| holds(&asked, f)) { bad.push(format!("{}: the question gives away {any:?}", t.id)); }
                if any.iter().any(|f| t.must_not.contains(f)) { bad.push(format!("{}: {any:?} is also forbidden", t.id)); }
            }
            match &t.tool {
                None if t.must.is_empty() || t.sources.is_empty() => bad.push(format!("{}: nothing to check", t.id)),
                None if t.kind == "tool" => bad.push(format!("{}: no tool", t.id)),
                Some(tool) => {
                    let spec = offered.iter().map(|o| &o["function"]).find(|f| f["name"] == tool.name.as_str());
                    let known = spec.is_some_and(|f| tool.args.as_object().into_iter().flatten().all(|(k, v)| {
                        let p = &f["parameters"]["properties"][k.as_str()];
                        p.is_object() && p["enum"].as_array().is_none_or(|e| e.contains(v))
                    }));
                    if !known { bad.push(format!("{}: the app does not offer {} {}", t.id, tool.name, tool.args)); }
                }
                _ => {}
            }
        }
        for s in eval.search.iter().filter(|s| s.lang == lang) {
            if !pieces.iter().any(|c| c.source == s.file && c.text.contains(&s.passage)) {
                bad.push(format!("{}: no piece of {} holds its passage whole", s.id, s.file));
            }
        }
    }
    Ok(bad)
}

// ── The server in between ────────────────────────────────────────────────────

/// One request to the model, as sent and as answered.
#[derive(Serialize, Clone, Default)]
struct Call {
    sent_chars: usize,
    tools: usize,
    num_ctx: Option<u64>,
    prompt_tokens: Option<u64>,
    answer_tokens: Option<u64>,
    load_ms: Option<u64>,
    ms: u128,
    /// The crate stopped waiting before the answer came.
    given_up: bool,
}

/// Sits between the crate and Ollama: fixes the temperature and the seed, which the app does not
/// send, notes each request, and refuses downloads.
struct Proxy {
    upstream: String,
    seed: u64,
    calls: Mutex<Vec<Call>>,
    http: reqwest::Client,
}

impl Proxy {
    async fn start(upstream: &str, seed: u64) -> Res<(Arc<Self>, String)> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = format!("http://{}", listener.local_addr()?);
        let proxy = Arc::new(Self { upstream: upstream.into(), seed, calls: Mutex::default(), http: reqwest::Client::new() });
        let this = proxy.clone();
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let this = this.clone();
                tokio::spawn(async move { let _ = this.answer(socket).await; });
            }
        });
        Ok((proxy, endpoint))
    }

    fn take_calls(&self) -> Vec<Call> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }

    async fn answer(&self, mut socket: TcpStream) -> Res<()> {
        let (method, path, mut body) = read_request(&mut socket).await?;
        if !["/", "/api/version", "/api/tags", "/api/ps", "/api/show", "/api/chat", "/api/embeddings"].contains(&path.as_str()) {
            return reply(&mut socket, 403, b"{\"error\":\"not allowed in the evaluation\"}").await;
        }
        let chat = path == "/api/chat";
        let mut call = Call::default();
        if chat {
            let mut sent: Value = serde_json::from_slice(&body)?;
            call = Call {
                sent_chars: sent["messages"].to_string().chars().count() + sent.get("tools").map_or(0, |t| t.to_string().chars().count()),
                tools: sent["tools"].as_array().map_or(0, Vec::len),
                num_ctx: sent["options"]["num_ctx"].as_u64(),
                ..call
            };
            sent["options"]["temperature"] = json!(0);
            sent["options"]["seed"] = json!(self.seed);
            body = serde_json::to_vec(&sent)?;
        }
        let started = Instant::now();
        let request = self.http.request(method.parse()?, format!("{}{path}", self.upstream))
            .header("content-type", "application/json").body(body);
        let forward = async {
            let response = request.send().await?;
            Ok::<_, reqwest::Error>((response.status().as_u16(), response.bytes().await?))
        };
        let mut end = [0u8; 1];
        let answer = tokio::select! {
            answer = forward => Some(answer),
            _ = socket.read(&mut end) => None,
        };
        if chat {
            call.ms = started.elapsed().as_millis();
            call.given_up = answer.is_none();
            if let Some(Ok((_, bytes))) = &answer {
                // The last line of a streamed answer carries the counts; a whole answer has one line.
                let last = bytes.split(|b| *b == b'\n').rfind(|l| !l.is_empty()).unwrap_or_default();
                let done: Value = serde_json::from_slice(last).unwrap_or_default();
                call.prompt_tokens = done["prompt_eval_count"].as_u64();
                call.answer_tokens = done["eval_count"].as_u64();
                call.load_ms = done["load_duration"].as_u64().map(|ns| ns / 1_000_000);
            }
            self.calls.lock().unwrap().push(call);
        }
        match answer {
            Some(Ok((status, bytes))) => reply(&mut socket, status, &bytes).await,
            Some(Err(e)) => reply(&mut socket, 502, e.to_string().as_bytes()).await,
            None => Ok(()),
        }
    }
}

async fn read_request(socket: &mut TcpStream) -> Res<(String, String, Vec<u8>)> {
    let (mut raw, mut buf) = (vec![], [0u8; 16_384]);
    loop {
        let n = socket.read(&mut buf).await?;
        if n == 0 { return Err("the request ended early".into()); }
        raw.extend_from_slice(&buf[..n]);
        let Some(head) = raw.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
        let text = String::from_utf8_lossy(&raw[..head]).to_lowercase();
        let length = text.lines().find_map(|l| l.strip_prefix("content-length:")).map_or(Ok(0), |v| v.trim().parse::<usize>())?;
        if raw.len() < head + 4 + length { continue }
        let first = String::from_utf8_lossy(&raw[..head]).lines().next().unwrap_or_default().to_string();
        let mut parts = first.split(' ');
        let (method, path) = (parts.next().unwrap_or_default().to_string(), parts.next().unwrap_or_default().to_string());
        return Ok((method, path, raw[head + 4..head + 4 + length].to_vec()));
    }
}

async fn reply(socket: &mut TcpStream, status: u16, body: &[u8]) -> Res<()> {
    let head = format!("HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
    socket.write_all(head.as_bytes()).await?;
    socket.write_all(body).await?;
    Ok(socket.flush().await?)
}

// ── Runs ─────────────────────────────────────────────────────────────────────

struct Options {
    mode: String,
    model: String,
    embedding: String,
    documented: bool,
    seed: u64,
    endpoint: String,
    out: PathBuf,
}

/// The app's settings, with the index in a folder of its own.
fn config(o: &Options, endpoint: &str, data_dir: PathBuf) -> EngineConfig {
    EngineConfig { data_dir, model_id: o.model.clone(), embedding_model: o.embedding.clone(), ollama_endpoint: endpoint.into(), context_window: 4096 }
}

async fn run(o: &Options) -> Res<Value> {
    let (eval, tools) = load()?;
    let bad = check(&eval, &tools)?;
    if !bad.is_empty() { return Err(bad.join("\n").into()); }

    let http = reqwest::Client::new();
    let installed: Value = http.get(format!("{}/api/tags", o.endpoint)).send().await?.json().await?;
    let needed: &[&String] = match o.mode.as_str() {
        "today" => &[&o.model, &o.embedding],
        "ideal" => &[&o.model],
        "search" => &[&o.embedding],
        other => return Err(format!("unknown mode {other}").into()),
    };
    for model in needed {
        let has = installed["models"].as_array().into_iter().flatten().any(|m| {
            m["name"].as_str().is_some_and(|n| n == model.as_str() || n.strip_suffix(":latest") == Some(model.as_str()))
        });
        if !has { return Err(format!("{model} is not installed; the evaluation does not download models").into()); }
    }

    let (proxy, endpoint) = Proxy::start(&o.endpoint, o.seed).await?;
    let mut result = if o.mode == "search" { search(o, &eval, &endpoint).await? } else {
        // The first question must not pay for loading the model.
        http.post(format!("{}/api/generate", o.endpoint)).json(&json!({ "model": o.model })).send().await?.error_for_status()?;
        tasks(o, &eval, &tools, &proxy, &endpoint).await?
    };
    let loaded: Value = http.get(format!("{}/api/ps", o.endpoint)).send().await?.json().await?;
    result["memory"] = loaded["models"].as_array().into_iter().flatten()
        .map(|m| json!({ "model": m["name"], "bytes": m["size"], "gpu_bytes": m["size_vram"] })).collect();
    Ok(result)
}

async fn tasks(o: &Options, eval: &Eval, tools: &[ToolSpec], proxy: &Proxy, endpoint: &str) -> Res<Value> {
    let mut rows = vec![];
    let mut passed: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    for lang in LANGS {
        let book = book(lang)?;
        let data_dir = o.out.join(file_name(&o.embedding));
        std::fs::create_dir_all(&data_dir)?;
        let engine = AssistantEngine::new(config(o, endpoint, data_dir))
            .for_project(Some(IndexedProject { id: lang.into(), folder: eval_dir().join(lang) }));
        if o.mode == "today" {
            engine.index_project(book.clone(), true, |_, _| {}).await?;
        }
        for task in eval.tasks.iter().filter(|t| t.lang == lang) {
            let started = Instant::now();
            let (answer, action) = if o.mode == "today" {
                // The panel sends no history.
                let turn = Router::new().chat_with(&task.question, &mut None, &engine, tools, None, &[]).await;
                if turn.source != "llm" {
                    return Err(format!("{}: the answer came from {}, not from the model", task.id, turn.source).into());
                }
                // Beside a written answer, the action comes from the keyword list: the writer gets both.
                let by_keywords = turn.action.as_ref().is_some_and(|a| a.summary != turn.text);
                let action = turn.action.filter(|_| !by_keywords || task.tool.is_some()).map(|a| (a.name, a.args));
                (if action.is_some() && !by_keywords { String::new() } else { turn.text }, action)
            } else {
                ideal(o, task, &book, tools, endpoint).await?
            };
            let answer = without_thinking(&answer);
            let faults = faults(task, &answer, action.as_ref().map(|(n, a)| (n.as_str(), a)));
            for key in [task.kind.clone(), lang.to_string(), "all".into()] {
                let n = passed.entry(key).or_default();
                n[0] += usize::from(faults.is_empty());
                n[1] += 1;
            }
            eprintln!("{} {} {}", if faults.is_empty() { "ok  " } else { "FAIL" }, task.id, faults.join("; "));
            rows.push(json!({
                "id": task.id, "lang": lang, "kind": task.kind, "passed": faults.is_empty(), "faults": faults,
                "answer": answer, "action": action, "ms": started.elapsed().as_millis(), "calls": proxy.take_calls(),
            }));
        }
    }
    Ok(json!({ "mode": o.mode, "model": o.model, "seed": o.seed, "passed": passed, "tasks": rows }))
}

async fn ideal(o: &Options, task: &Task, book: &[(String, String)], tools: &[ToolSpec], endpoint: &str) -> Res<(String, Option<(String, Value)>)> {
    let system = if task.tool.is_some() { router::TOOL_SYSTEM_PROMPT.to_string() } else {
        let passages: Vec<RetrievedChunk> = task.sources.iter()
            .filter_map(|s| source(book, s).map(|text| RetrievedChunk { text: text.into(), source: s.clone(), score: 1.0 })).collect();
        build_system_prompt(&passages, None, &task.lang)
    };
    let mut messages = vec![ChatMessage { role: "system".into(), content: system }];
    messages.extend(task.history.iter().cloned());
    messages.push(ChatMessage { role: "user".into(), content: task.question.clone() });
    let mut payload = json!({ "model": o.model, "messages": messages, "stream": false, "think": false, "options": { "num_ctx": IDEAL_CONTEXT } });
    if task.tool.is_some() { payload["tools"] = json!(router::build_tools(tools)); }
    let body: Value = reqwest::Client::new().post(format!("{endpoint}/api/chat")).json(&payload).send().await?.error_for_status()?.json().await?;
    let call = &body["message"]["tool_calls"][0]["function"];
    let action = call["name"].as_str().map(|name| router::repair_call(name, call["arguments"].clone(), tools));
    Ok((body["message"]["content"].as_str().unwrap_or_default().into(), action))
}

/// How each model's card says to write a question and a passage.
fn forms(embedding: &str) -> Res<(&'static str, &'static str)> {
    Ok(match embedding.split(':').next().unwrap_or_default() {
        "nomic-embed-text" => ("search_query: ", "search_document: "),
        "qwen3-embedding" => ("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", ""),
        other => return Err(format!("no documented form is known for {other}").into()),
    })
}

async fn search(o: &Options, eval: &Eval, endpoint: &str) -> Res<Value> {
    let (ask, file) = if o.documented { forms(&o.embedding)? } else { ("", "") };
    let backend = OllamaBackend::new(config(o, endpoint, o.out.join("index")));
    let started = Instant::now();
    let (mut rows, mut found) = (vec![], BTreeMap::<&str, [usize; 2]>::new());
    for lang in LANGS {
        let mut pieces = vec![];
        for c in chunks(lang)? {
            let v = backend.embed(&format!("{file}{}", c.text)).await?;
            pieces.push((c, v));
        }
        let questions = eval.search.iter().filter(|s| s.lang == lang).map(|s| (s.question.as_str(), Some(s)))
            .chain(eval.unrelated.iter().filter(|u| u.lang == lang).map(|u| (u.question.as_str(), None)));
        for (question, wanted) in questions {
            let q = backend.embed(&format!("{ask}{question}")).await?;
            let mut ranked: Vec<(f32, &rag::Chunk)> = pieces.iter().map(|(c, v)| (cosine(&q, v), c)).collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            let hit = wanted.and_then(|s| ranked.iter().position(|(_, c)| c.source == s.file && c.text.contains(&s.passage)));
            if wanted.is_some() {
                let n = found.entry(lang).or_default();
                n[0] += usize::from(hit.is_some_and(|i| i < TOP_K));
                n[1] += 1;
            }
            rows.push(json!({
                "id": wanted.map(|s| &s.id), "lang": lang, "question": question, "rank": hit.map(|i| i + 1),
                "passage_score": hit.map(|i| ranked[i].0), "top_score": ranked[0].0, "fifth_score": ranked[TOP_K - 1].0,
            }));
        }
    }
    Ok(json!({ "mode": "search", "model": o.embedding, "forms": o.documented, "seed": o.seed,
        "ms": started.elapsed().as_millis(), "in_top_5": found, "questions": rows }))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(f32::MIN_POSITIVE)
}

fn file_name(model: &str) -> String {
    model.replace(|c: char| !c.is_alphanumeric() && c != '.' && c != '-', "_")
}

fn options() -> Res<Options> {
    let mut o = Options {
        mode: String::new(), model: String::new(), embedding: "nomic-embed-text".into(), documented: false,
        seed: 7, endpoint: "http://127.0.0.1:11434".into(), out: PathBuf::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(name) = args.next() {
        let value = args.next().ok_or(format!("{name} needs a value"))?;
        match name.as_str() {
            "--mode" => o.mode = value,
            "--model" => o.model = value,
            "--embedding" => o.embedding = value,
            "--forms" => o.documented = match value.as_str() { "documented" => true, "plain" => false, _ => return Err("--forms is plain or documented".into()) },
            "--seed" => o.seed = value.parse()?,
            "--endpoint" => o.endpoint = value.trim_end_matches('/').into(),
            "--out" => o.out = value.into(),
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    if o.out.as_os_str().is_empty() { return Err("--out <dir> is needed, outside the repository".into()); }
    std::fs::create_dir_all(&o.out)?;
    o.out = o.out.canonicalize()?;
    if o.out.ancestors().any(|d| d.join(".git").exists()) { return Err("--out is inside a git repository".into()); }
    Ok(o)
}

#[tokio::main]
async fn main() -> Res<()> {
    if std::env::args().nth(1).as_deref() == Some("--check") {
        let (eval, tools) = load()?;
        let bad = check(&eval, &tools)?;
        if !bad.is_empty() { return Err(bad.join("\n").into()); }
        println!("{} tasks, {} search questions: ok", eval.tasks.len(), eval.search.len());
        return Ok(());
    }
    let o = options()?;
    let result = run(&o).await?;
    let form = if o.mode != "search" { "" } else if o.documented { "-documented" } else { "-plain" };
    let model = if o.mode == "search" { &o.embedding } else { &o.model };
    let path = o.out.join(format!("{}-{}{form}.json", file_name(model), o.mode));
    std::fs::write(&path, serde_json::to_vec_pretty(&result)?)?;
    println!("{}\n{}", result.get("passed").or(result.get("in_top_5")).unwrap_or(&Value::Null), path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(extra: Value) -> Task {
        let mut t = json!({ "id": "t", "lang": "es", "kind": "chapter", "question": "?", "sources": [] });
        t.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value(t).unwrap()
    }

    #[test]
    fn the_tasks_are_sound() {
        let (eval, tools) = load().unwrap();
        assert_eq!(check(&eval, &tools).unwrap(), Vec::<String>::new());
    }

    #[test]
    fn a_broken_task_is_reported() {
        let (mut eval, tools) = load().unwrap();
        eval.tasks[0].must = vec![vec!["submarino".into()]];
        eval.tasks[1].question = "the notebook?".into();
        eval.search[0].passage = "not in the book".into();
        let bad = check(&eval, &tools).unwrap().join("\n");
        assert!(bad.contains("is not in its files") && bad.contains("gives away") && bad.contains("holds its passage whole"), "{bad}");
    }

    #[test]
    fn a_written_answer_needs_its_facts_and_its_language() {
        let t = task(json!({ "must": [["tres", "3"], ["trueno*"]], "must_not": ["tomas"] }));
        assert!(faults(&t, "Son 3, y teme a los Truenos.", None).is_empty());
        assert_eq!(faults(&t, "Son treinta y teme los truenos de la costa.", None), ["missing: tres | 3"]);
        assert_eq!(faults(&t, "Son tres truenos, dice Tomás.", None), ["wrong: tomas"]);
        assert_eq!(faults(&t, "There are 3 of the trueno and that is it.", None), ["wrong language"]);
        assert_eq!(faults(&t, "", Some(("search", &json!({})))), ["called search and answered nothing"]);
        assert!(in_language("What is the question in chapter two?", "en"));
    }

    #[test]
    fn a_tool_task_needs_the_right_call() {
        let t = task(json!({ "tool": { "name": "search", "args": { "query": "aliviadero" } } }));
        assert!(faults(&t, "", Some(("search", &json!({ "query": "«Aliviadero»" })))).is_empty());
        assert_eq!(faults(&t, "", Some(("search", &json!({ "query": "agua" })))), ["wrong query: \"agua\""]);
        assert_eq!(faults(&t, "", Some(("list_binder", &json!({})))), ["called list_binder"]);
        assert_eq!(faults(&t, "Claro.", None), ["no tool called"]);
    }

    #[test]
    fn thinking_is_not_part_of_the_answer() {
        assert_eq!(without_thinking("<think>verde</think>\nAzul."), "Azul.");
        assert_eq!(without_thinking("Azul. <think>verde"), "Azul.");
    }

    /// An Ollama that embeds every text alike, calls `search` when offered tools and otherwise says "verde".
    async fn model() -> (String, Arc<Mutex<Vec<(String, Value)>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(vec![]));
        let log = seen.clone();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let Ok((_, path, body)) = read_request(&mut socket).await else { continue };
                let sent: Value = serde_json::from_slice(&body).unwrap_or_default();
                let answer = match path.as_str() {
                    "/api/tags" => json!({ "models": [{ "name": "m:1" }, { "name": "nomic-embed-text:latest" }] }),
                    "/api/ps" => json!({ "models": [{ "name": "m:1", "size": 5, "size_vram": 5 }] }),
                    "/api/embeddings" => json!({ "embedding": [1.0, 2.0] }),
                    "/api/chat" if sent["tools"].is_array() => json!({ "done": true, "prompt_eval_count": 9, "message": { "content": "",
                        "tool_calls": [{ "function": { "name": "search", "arguments": { "query": "spillway" } } }] } }),
                    _ => json!({ "done": true, "prompt_eval_count": 4, "message": { "content": "verde" } }),
                };
                log.lock().unwrap().push((path, sent));
                let _ = reply(&mut socket, 200, format!("{answer}\n").as_bytes()).await;
            }
        });
        (endpoint, seen)
    }

    fn run_options(mode: &str, endpoint: &str, out: &Path) -> Options {
        Options { mode: mode.into(), model: "m:1".into(), embedding: "nomic-embed-text".into(), documented: true, seed: 7, endpoint: endpoint.into(), out: out.into() }
    }

    #[tokio::test]
    async fn each_mode_runs_and_every_request_is_fixed_and_noted() {
        let (endpoint, seen) = model().await;
        let out = tempfile::tempdir().unwrap();
        for mode in ["today", "ideal"] {
            let r = run(&run_options(mode, &endpoint, out.path())).await.unwrap();
            assert_eq!(r["passed"]["all"][1], 30, "{mode}");
            assert_eq!(r["passed"]["tool"][0], 1, "{mode}: only the English search matches");
            assert!(r["tasks"].as_array().unwrap().iter().all(|t| t["calls"][0]["prompt_tokens"].is_u64()), "{mode}");
            assert_eq!(r["memory"][0]["bytes"], 5);
        }
        let found = run(&run_options("search", &endpoint, out.path())).await.unwrap();
        assert_eq!(found["in_top_5"]["es"][1], 10);
        let seen = seen.lock().unwrap();
        let chats: Vec<&Value> = seen.iter().filter(|(p, _)| p == "/api/chat").map(|(_, b)| b).collect();
        assert!(chats.iter().all(|b| b["options"]["temperature"] == 0 && b["options"]["seed"] == 7));
        assert!(chats.iter().any(|b| b["options"]["num_ctx"] == IDEAL_CONTEXT));
        assert!(chats.iter().any(|b| b["tools"].is_array() && b["options"]["num_ctx"].is_null()), "the app's first request names no context size");
    }

    #[tokio::test]
    async fn a_missing_model_stops_the_run_and_nothing_is_downloaded() {
        let (endpoint, seen) = model().await;
        let out = tempfile::tempdir().unwrap();
        let mut o = run_options("today", &endpoint, out.path());
        o.model = "other:1".into();
        assert!(run(&o).await.unwrap_err().to_string().contains("not installed"));
        let (_, proxy) = Proxy::start(&endpoint, 7).await.unwrap();
        let pull = reqwest::Client::new().post(format!("{proxy}/api/pull")).body("{}").send().await.unwrap();
        assert_eq!(pull.status(), 403);
        assert!(seen.lock().unwrap().iter().all(|(p, _)| p == "/api/tags"));
    }
}
