//! Stdio JSON-RPC 2.0 MCP transport and lifetime ownership for the four
//! conversion tools.
mod failure;
mod jobs;
mod tools;

use failure::Failure;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader},
    sync::Mutex as AsyncMutex,
    task::JoinHandle,
};

const SUPPORTED_VERSIONS: &[&str] = &[
    "2026-07-28",
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
];
const MODERN_VERSION: &str = "2026-07-28";
const DEFAULT_LEGACY_VERSION: &str = "2025-11-25";
const INSTRUCTIONS: &str = "Convert local documents and HTTP(S) pages to Markdown. Use batch_convert and job_status for multiple sources. Results are written to disk; read markdown_file when the inline result is truncated. LLM requires MODEL and a provider key or configured llm.model_list.";

struct Work {
    closing: bool,
    handles: Vec<crate::task::Blocking<()>>,
}

struct State {
    browser_runtime: markitai_core::BrowserRuntime,
    config_path: Option<PathBuf>,
    overrides: Option<Value>,
    jobs: Mutex<jobs::Table>,
    background: Mutex<Vec<JoinHandle<()>>>,
    work: Mutex<Work>,
    closing: AtomicBool,
}

impl State {
    fn config(&self) -> Result<Value, String> {
        markitai_core::config::load(self.config_path.as_deref(), self.overrides.clone())
            .map_err(|error| error.to_string())
    }

    async fn convert(
        self: &Arc<Self>,
        source: String,
        directory: PathBuf,
        options: tools::Options,
        runtime: Option<Arc<markitai_core::LlmRuntime>>,
    ) -> Result<Value, Failure> {
        let (send, receive) = tokio::sync::oneshot::channel();
        {
            let mut work = self.work.lock().unwrap();
            if work.closing {
                return Err("MCP server is shutting down".into());
            }
            work.handles.retain(|handle| !handle.is_finished());
            let state = self.clone();
            work.handles.push(crate::task::blocking(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    tools::convert(&state, &source, directory, options, runtime.as_deref())
                }))
                .unwrap_or_else(|_| Err("internal conversion error".into()));
                let _ = send.send(result);
            }));
        }
        receive
            .await
            .map_err(|_| "internal conversion error".to_owned())?
    }

    /// Stop admitting conversions and starting queued batch items; work
    /// already running continues.
    fn close_dispatch(&self) {
        self.closing.store(true, Ordering::SeqCst);
        self.work.lock().unwrap().closing = true;
    }

    async fn shutdown(&self) {
        self.close_dispatch();
        let tasks = std::mem::take(&mut *self.background.lock().unwrap());
        for task in tasks {
            let _ = task.await;
        }
        let tasks = std::mem::take(&mut self.work.lock().unwrap().handles);
        for task in tasks {
            let _ = task.await;
        }
        self.browser_runtime.close();
    }
}

/// The client's input, which calls `on_end` the first time it reaches its
/// end. A client closing its input ends the session; dispatch stops then,
/// not only once the MCP session has finished tearing down, so a batch
/// does not start a queued item (and a paid request) after the client left.
struct ClosingInput<R, F> {
    inner: R,
    on_end: Option<F>,
}

impl<R, F> ClosingInput<R, F> {
    fn new(inner: R, on_end: F) -> Self {
        ClosingInput {
            inner,
            on_end: Some(on_end),
        }
    }
}

impl<R: tokio::io::AsyncRead + Unpin, F: FnOnce() + Unpin> tokio::io::AsyncRead
    for ClosingInput<R, F>
{
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
        buffer: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        let (room, before) = (buffer.remaining() > 0, buffer.filled().len());
        let poll = std::pin::Pin::new(&mut self.inner).poll_read(context, buffer);
        if room
            && matches!(poll, std::task::Poll::Ready(Ok(())))
            && buffer.filled().len() == before
            && let Some(on_end) = self.on_end.take()
        {
            on_end();
        }
        poll
    }
}

fn server_info() -> Value {
    json!({
        "name": "markitai",
        "version": markitai_core::VERSION,
    })
}

fn capabilities() -> Value {
    json!({
        "tools": {},
    })
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        },
    })
}

fn effective_protocol_version(params: Option<&Value>, negotiated: Option<&str>) -> Option<String> {
    if let Some(version) = params
        .and_then(|value| value.get("_meta"))
        .and_then(|meta| meta.get("io.modelcontextprotocol/protocolVersion"))
        .and_then(Value::as_str)
    {
        return Some(version.to_owned());
    }
    negotiated.map(str::to_owned)
}

fn is_modern(version: Option<&str>) -> bool {
    version.is_some_and(|v| v >= MODERN_VERSION)
}

async fn handle_request(
    state: &Arc<State>,
    method: &str,
    params: Option<Value>,
    id: Value,
    protocol_version: Option<&str>,
) -> Value {
    match method {
        "ping" => {
            // The 2026-07-28 protocol removed ping.
            if is_modern(protocol_version) {
                jsonrpc_error(id, -32601, "Method not found: ping")
            } else {
                jsonrpc_result(id, json!({}))
            }
        }
        "tools/list" => {
            let mut result = json!({
                "tools": tools::definitions(),
            });
            // 2026-07-28 requires cache directives on tools/list. Earlier
            // protocol versions keep their original result shape.
            if is_modern(protocol_version)
                && let Some(object) = result.as_object_mut()
            {
                object.insert("ttlMs".to_owned(), json!(0));
                object.insert("cacheScope".to_owned(), json!("private"));
            }
            jsonrpc_result(id, result)
        }
        "tools/call" => {
            let Some(params) = params.and_then(|value| value.as_object().cloned()) else {
                return jsonrpc_error(id, -32602, "Invalid params: expected object");
            };
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return jsonrpc_error(id, -32602, "Invalid params: missing tool name");
            };
            let arguments = match params.get("arguments") {
                Some(Value::Object(map)) => Value::Object(map.clone()),
                Some(Value::Null) | None => Value::Object(serde_json::Map::new()),
                Some(_) => {
                    return jsonrpc_error(
                        id,
                        -32602,
                        "Invalid params: arguments must be an object",
                    );
                }
            };
            let result = match tools::dispatch(state, name, arguments).await {
                Ok(value) => {
                    let text = serde_json::to_string_pretty(&value).expect("JSON value serializes");
                    json!({
                        "content": [{ "type": "text", "text": text }],
                        "structuredContent": value,
                        "isError": false,
                    })
                }
                Err(failure) => {
                    let mut body = json!({
                        "content": [{
                            "type": "text",
                            "text": format!("Error executing tool {name}: {}", failure.message),
                        }],
                        "isError": true,
                    });
                    if let Some(diagnostics) = failure.diagnostics
                        && let Some(object) = body.as_object_mut()
                    {
                        object.insert(
                            "structuredContent".to_owned(),
                            json!({
                                "error": failure.message,
                                "diagnostics": diagnostics,
                            }),
                        );
                    }
                    body
                }
            };
            jsonrpc_result(id, result)
        }
        _ => jsonrpc_error(id, -32601, format!("Method not found: {method}")),
    }
}

async fn write_message<W: AsyncWrite + Unpin>(
    writer: &Arc<AsyncMutex<W>>,
    message: &Value,
) -> std::io::Result<()> {
    let mut line = serde_json::to_string(message).expect("JSON-RPC response serializes");
    line.push('\n');
    let mut out = writer.lock().await;
    out.write_all(line.as_bytes()).await?;
    out.flush().await
}

async fn serve_stdio<R, W>(state: Arc<State>, input: R, output: W) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let mut reader = BufReader::new(input);
    let writer = Arc::new(AsyncMutex::new(output));
    let mut negotiated_version: Option<String> = None;
    let mut in_flight: Vec<JoinHandle<()>> = Vec::new();
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line).await {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => return Err("MCP session failed".to_owned()),
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Unparsable JSON lines are ignored so the stdio session stays usable.
        let Ok(Value::Object(mut message)) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let id = message.remove("id");
        let Some(method) = message.remove("method").and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        }) else {
            if let Some(id) = id {
                let response = jsonrpc_error(id, -32600, "Invalid Request: missing method");
                let _ = write_message(&writer, &response).await;
            }
            continue;
        };
        let params = message.remove("params");

        // Notifications carry no `id` and elicit no response.
        let Some(id) = id else {
            continue;
        };

        // Handshake/discovery methods update session state inline before
        // subsequent requests execute.
        if method == "server/discover" {
            let response = jsonrpc_result(
                id,
                json!({
                    "supportedVersions": SUPPORTED_VERSIONS,
                    "capabilities": capabilities(),
                    "serverInfo": server_info(),
                    "instructions": INSTRUCTIONS,
                }),
            );
            let _ = write_message(&writer, &response).await;
            continue;
        }
        if method == "initialize" {
            let requested = params
                .as_ref()
                .and_then(|value| value.get("protocolVersion"))
                .and_then(Value::as_str);
            let chosen = requested
                .filter(|version| SUPPORTED_VERSIONS.contains(version))
                .unwrap_or(DEFAULT_LEGACY_VERSION);
            negotiated_version = Some(chosen.to_owned());
            let response = jsonrpc_result(
                id,
                json!({
                    "protocolVersion": chosen,
                    "capabilities": capabilities(),
                    "serverInfo": server_info(),
                    "instructions": INSTRUCTIONS,
                }),
            );
            let _ = write_message(&writer, &response).await;
            continue;
        }

        let protocol_version =
            effective_protocol_version(params.as_ref(), negotiated_version.as_deref());
        in_flight.retain(|handle| !handle.is_finished());
        let state = state.clone();
        let writer = writer.clone();
        in_flight.push(tokio::spawn(async move {
            let response =
                handle_request(&state, &method, params, id, protocol_version.as_deref()).await;
            let _ = write_message(&writer, &response).await;
        }));
    }

    for handle in in_flight {
        let _ = handle.await;
    }
    Ok(())
}

pub fn run(config_path: Option<PathBuf>, overrides: Option<Value>) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|_| "Cannot initialize MCP runtime".to_owned())?;
    let state = Arc::new(State {
        browser_runtime: markitai_core::BrowserRuntime::new(8)
            .map_err(|error| error.to_string())?,
        config_path,
        overrides,
        jobs: Mutex::new(jobs::Table::default()),
        background: Mutex::new(Vec::new()),
        work: Mutex::new(Work {
            closing: false,
            handles: Vec::new(),
        }),
        closing: AtomicBool::new(false),
    });
    let result = runtime.block_on(async {
        let input = ClosingInput::new(tokio::io::stdin(), {
            let state = state.clone();
            move || state.close_dispatch()
        });
        let session = serve_stdio(state.clone(), input, tokio::io::stdout());
        let result = tokio::select! {
            result = session => result,
            _ = tokio::signal::ctrl_c() => Ok(()),
        };
        state.shutdown().await;
        result
    });
    // All conversion work has drained. Tokio's stdin reader can remain blocked
    // after SIGINT until the parent closes its pipe; it must not delay exit.
    runtime.shutdown_timeout(Duration::from_millis(100));
    result
}

#[cfg(test)]
mod closing_input_tests {
    use super::ClosingInput;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn the_end_of_input_is_reported_once_and_only_at_the_end() {
        let ends = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = ends.clone();
        let mut input = ClosingInput::new(&b"request\n"[..], move || {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        let mut line = [0u8; 4];
        input.read_exact(&mut line).await.unwrap();
        assert_eq!(ends.load(Ordering::SeqCst), 0);
        let mut rest = Vec::new();
        input.read_to_end(&mut rest).await.unwrap();
        assert_eq!(rest, b"est\n");
        assert_eq!(ends.load(Ordering::SeqCst), 1);
        // Reading past the end again does not report it twice.
        assert_eq!(input.read(&mut line).await.unwrap(), 0);
        assert_eq!(ends.load(Ordering::SeqCst), 1);
    }
}
