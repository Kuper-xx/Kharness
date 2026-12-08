use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use reqwest::Client;
use serde_json::{Value, json};

use crate::tools::{
    Tool, ToolContext, ToolError, ToolOutput, ToolSpec, sanitize_command_output,
    truncate_head_tail,
};

const MAX_FETCH_RAW_BYTES: usize = 512 * 1024;
const USER_AGENT: &str = "kharness/0.1";

/// Lightweight internet search tool combining Bing RSS, DuckDuckGo Instant Answer, and live weather.
#[derive(Debug, Default)]
pub struct WebSearchTool;

impl Tool for WebSearchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "web_search".to_string(),
            description: "Web search (snippets + live weather/instant answers)".to_string(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search query" },
                    "max_results": { "type": "integer", "minimum": 1, "maximum": 8, "description": "Max hits (default 5)" }
                },
                "required": ["query"],
                "additionalProperties": false
            }),
            requires_confirm: false,
            mutates_workspace: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + 'a>> {
        Box::pin(async move { execute_web_search(&args, ctx).await })
    }
}

/// Lightweight URL reader converting HTML pages or text endpoints into compact plain text.
#[derive(Debug, Default)]
pub struct WebFetchTool;

impl Tool for WebFetchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "web_fetch".to_string(),
            description: "Fetch URL as clean plain text".to_string(),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string", "description": "HTTP(S) URL" }
                },
                "required": ["url"],
                "additionalProperties": false
            }),
            requires_confirm: false,
            mutates_workspace: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + 'a>> {
        Box::pin(async move { execute_web_fetch(&args, ctx).await })
    }
}

fn build_http_client(timeout_secs: u64) -> Result<Client, ToolError> {
    Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .build()
        .map_err(|e| ToolError::Io {
            name: "web".to_string(),
            source: std::io::Error::other(e.to_string()),
        })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SearchHit {
    title: String,
    link: String,
    snippet: String,
}

async fn execute_web_search(args: &Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ToolError::InvalidArgs {
            name: "web_search".to_string(),
            message: "missing non-empty string parameter `query`".to_string(),
        })?;

    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .map(|n| n.clamp(1, 8))
        .unwrap_or(5);

    let search_timeout = ctx.timeout_secs.clamp(1, 10);
    let client = build_http_client(search_timeout)?;

    let weather_loc = extract_weather_location(query);
    let weather_fut = async {
        match weather_loc.as_deref() {
            Some(loc) => fetch_live_weather(&client, loc).await,
            None => None,
        }
    };
    let bing_fut = fetch_bing_rss(&client, query, max_results, search_timeout);

    let (live_weather, bing_hits) = tokio::join!(weather_fut, bing_fut);
    let hits = if bing_hits.is_empty() {
        fetch_duckduckgo_instant(&client, query, max_results).await
    } else {
        bing_hits
    };

    let mut out = String::new();
    if let Some(weather) = live_weather {
        out.push_str(&format!("[live weather] {weather}\n"));
    }
    for (idx, hit) in hits.iter().take(max_results).enumerate() {
        out.push_str(&format!("{}. {}\n", idx + 1, hit.title));
        if !hit.link.is_empty() {
            out.push_str(&format!("   {}\n", hit.link));
        }
        if !hit.snippet.is_empty() {
            out.push_str(&format!("   {}\n", hit.snippet));
        }
    }

    if out.trim().is_empty() {
        out = format!("No web results found for `{query}`.");
    }

    let (content, truncated) = truncate_head_tail(&out, ctx.max_output_bytes);
    Ok(ToolOutput {
        content,
        exit_code: Some(0),
        truncated,
        is_error: false,
    })
}

async fn fetch_live_weather(client: &Client, location: &str) -> Option<String> {
    let loc_part = if location.is_empty() {
        String::new()
    } else {
        url_encode(location)
    };
    let url = format!(
        "https://wttr.in/{loc_part}?format=%25l:+%25C+%25t+(feels+%25f,+humidity+%25h,+wind+%25w)"
    );
    let resp = client
        .get(&url)
        .timeout(Duration::from_millis(3500))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = resp.text().await.ok()?;
    let trimmed = body.trim();
    if trimmed.is_empty()
        || trimmed.contains("Unknown location")
        || trimmed.starts_with('<')
        || trimmed.len() > 220
    {
        return None;
    }
    Some(trimmed.lines().next().unwrap_or(trimmed).trim().to_string())
}

async fn fetch_bing_rss(
    client: &Client,
    query: &str,
    max_results: usize,
    timeout_secs: u64,
) -> Vec<SearchHit> {
    let url = format!("https://www.bing.com/search?format=rss&q={}", url_encode(query));
    let Ok(resp) = client
        .get(&url)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
    else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(xml) = resp.text().await else {
        return Vec::new();
    };
    parse_bing_rss_items(&xml, max_results)
}

async fn fetch_duckduckgo_instant(
    client: &Client,
    query: &str,
    max_results: usize,
) -> Vec<SearchHit> {
    let url = format!(
        "https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1",
        url_encode(query)
    );
    let Ok(resp) = client
        .get(&url)
        .timeout(Duration::from_secs(5))
        .send()
        .await
    else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(val) = resp.json::<Value>().await else {
        return Vec::new();
    };

    let mut hits = Vec::new();
    if let Some(abs) = val
        .get("AbstractText")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let heading = val
            .get("Heading")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Instant Answer");
        let link = val
            .get("AbstractURL")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        hits.push(SearchHit {
            title: heading.to_string(),
            link,
            snippet: cap_chars(abs, 180),
        });
    }

    if let Some(related) = val.get("RelatedTopics").and_then(Value::as_array) {
        collect_ddg_topics(related, max_results, &mut hits);
    }
    hits.truncate(max_results);
    hits
}

fn collect_ddg_topics(items: &[Value], max_results: usize, out: &mut Vec<SearchHit>) {
    for item in items {
        if out.len() >= max_results {
            break;
        }
        if let Some(nested) = item.get("Topics").and_then(Value::as_array) {
            collect_ddg_topics(nested, max_results, out);
            continue;
        }
        let Some(text) = item
            .get("Text")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let link = item
            .get("FirstURL")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        out.push(SearchHit {
            title: cap_chars(text, 90),
            link,
            snippet: if text.chars().count() > 90 {
                cap_chars(text, 180)
            } else {
                String::new()
            },
        });
    }
}

async fn execute_web_fetch(args: &Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
    let url = args
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ToolError::InvalidArgs {
            name: "web_fetch".to_string(),
            message: "missing non-empty string parameter `url`".to_string(),
        })?;

    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(ToolError::InvalidArgs {
            name: "web_fetch".to_string(),
            message: "`url` must start with `http://` or `https://`".to_string(),
        });
    }

    let timeout_secs = ctx.timeout_secs.clamp(1, 15);
    let client = build_http_client(timeout_secs)?;
    let mut resp = client
        .get(url)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .map_err(|e| ToolError::Io {
            name: "web_fetch".to_string(),
            source: std::io::Error::other(e.to_string()),
        })?;

    let status = resp.status();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| ToolError::Io {
        name: "web_fetch".to_string(),
        source: std::io::Error::other(e.to_string()),
    })? {
        if buf.len() >= MAX_FETCH_RAW_BYTES {
            break;
        }
        let take = (MAX_FETCH_RAW_BYTES - buf.len()).min(chunk.len());
        buf.extend_from_slice(&chunk[..take]);
    }

    let raw = String::from_utf8_lossy(&buf).into_owned();
    if !status.is_success() {
        let snippet = cap_chars(raw.trim(), 300);
        return Ok(ToolOutput {
            content: format!("HTTP {status}: {snippet}"),
            exit_code: Some(i32::from(status.as_u16())),
            truncated: false,
            is_error: true,
        });
    }

    let cleaned = if content_type.contains("html") || raw.trim_start().starts_with('<') {
        html_to_compact_text(&raw)
    } else {
        sanitize_command_output(&raw)
    };

    let text = if cleaned.trim().is_empty() {
        "(empty response body)".to_string()
    } else {
        cleaned
    };

    let (content, truncated) = truncate_head_tail(&text, ctx.max_output_bytes);
    Ok(ToolOutput {
        content,
        exit_code: Some(0),
        truncated,
        is_error: false,
    })
}

pub(crate) fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push('%');
            out.push(hex_digit((b >> 4) & 0xf));
            out.push(hex_digit(b & 0xf));
        }
    }
    out
}

fn hex_digit(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'A' + (n - 10)) as char,
        _ => '0',
    }
}

pub(crate) fn extract_weather_location(query: &str) -> Option<String> {
    const WEATHER_TRIGGERS: &[&str] = &[
        "temperatura",
        "temperature",
        "clima",
        "weather",
        "forecast",
        "pronostico",
        "pronóstico",
        "llueve",
        "lluvia",
    ];
    const STOP_WORDS: &[&str] = &[
        "que",
        "qué",
        "cual",
        "cuál",
        "como",
        "cómo",
        "es",
        "la",
        "el",
        "lo",
        "de",
        "del",
        "en",
        "in",
        "for",
        "at",
        "the",
        "a",
        "temperatura",
        "temperature",
        "clima",
        "weather",
        "tiempo",
        "forecast",
        "pronostico",
        "pronóstico",
        "llueve",
        "lluvia",
        "actual",
        "ahora",
        "hoy",
        "now",
        "today",
        "real",
        "hace",
        "hay",
        "esta",
        "está",
        "grados",
        "currently",
        "current",
        "live",
    ];

    let lower = query.to_lowercase();
    if !WEATHER_TRIGGERS.iter().any(|w| lower.contains(w)) {
        return None;
    }

    let kept: Vec<&str> = query
        .split_whitespace()
        .map(|tok| tok.trim_matches(|c: char| matches!(c, '?' | '¿' | '¡' | '!' | '.' | ',' | ':' | ';')))
        .filter(|tok| !tok.is_empty())
        .filter(|tok| {
            let t_low = tok.to_lowercase();
            !STOP_WORDS.contains(&t_low.as_str())
        })
        .collect();

    let loc = kept.join(" ");
    if loc.chars().count() > 48 {
        Some(String::new())
    } else {
        Some(loc)
    }
}

fn parse_bing_rss_items(xml: &str, max_results: usize) -> Vec<SearchHit> {
    let mut hits = Vec::new();
    let lower = xml.to_ascii_lowercase();
    let mut cursor = 0usize;

    while hits.len() < max_results {
        let Some(rel_start) = lower[cursor..].find("<item") else {
            break;
        };
        let item_start = cursor + rel_start;
        let Some(tag_end_rel) = lower[item_start..].find('>') else {
            break;
        };
        let body_start = item_start + tag_end_rel + 1;
        let Some(close_rel) = lower[body_start..].find("</item>") else {
            break;
        };
        let item_body = &xml[body_start..body_start + close_rel];
        cursor = body_start + close_rel + "</item>".len();

        let title = extract_xml_tag(item_body, "title")
            .map(|s| decode_html_entities(&strip_tags(&s)))
            .unwrap_or_default();
        let link = extract_xml_tag(item_body, "link")
            .map(|s| decode_html_entities(s.trim()))
            .unwrap_or_default();
        let snippet = extract_xml_tag(item_body, "description")
            .map(|s| cap_chars(&collapse_ws(&decode_html_entities(&strip_tags(&s))), 180))
            .unwrap_or_default();

        if title.trim().is_empty() && link.trim().is_empty() {
            continue;
        }
        hits.push(SearchHit {
            title: collapse_ws(title.trim()),
            link,
            snippet,
        });
    }

    hits
}

fn extract_xml_tag(block: &str, tag: &str) -> Option<String> {
    let lower = block.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start = lower.find(&open)?;
    let after_name = start + open.len();
    let next_byte = lower.as_bytes().get(after_name).copied()?;
    if !matches!(next_byte, b'>' | b' ' | b'\t' | b'\r' | b'\n') {
        return None;
    }
    let gt = lower[start..].find('>')?;
    let val_start = start + gt + 1;
    let val_end_rel = lower[val_start..].find(&close)?;
    let mut inner = block[val_start..val_start + val_end_rel].trim();
    if let Some(after_cdata) = inner.strip_prefix("<![CDATA[")
        && let Some(stripped) = after_cdata.strip_suffix("]]>")
    {
        inner = stripped.trim();
    }
    Some(inner.to_string())
}

pub(crate) fn html_to_compact_text(raw: &str) -> String {
    let title = extract_xml_tag(raw, "title")
        .map(|t| collapse_ws(&decode_html_entities(&strip_tags(&t))))
        .filter(|t| !t.is_empty());

    let mut stripped = strip_tag_block(raw, "<!--", "-->");
    for block_tag in ["script", "style", "noscript", "svg", "nav", "footer"] {
        let open = format!("<{block_tag}");
        let close = format!("</{block_tag}>");
        stripped = strip_tag_block(&stripped, &open, &close);
    }

    // Replace closing/self-closing block tags with newlines before stripping remaining tags.
    let mut with_breaks = String::with_capacity(stripped.len());
    let mut chars = stripped.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '<' {
            let mut tag_buf = String::new();
            for tc in chars.by_ref() {
                if tc == '>' {
                    break;
                }
                tag_buf.push(tc);
            }
            let tag_name = tag_buf
                .trim_start_matches('/')
                .split(|ch: char| ch.is_whitespace() || ch == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(
                tag_name.as_str(),
                "p" | "br" | "div" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
                    | "section"
                    | "article"
            ) {
                with_breaks.push('\n');
            }
        } else {
            with_breaks.push(c);
        }
    }

    let decoded = decode_html_entities(&with_breaks);
    let mut lines: Vec<String> = Vec::new();
    let mut blank_run = 0usize;
    for raw_line in decoded.lines() {
        let clean = collapse_ws(raw_line.trim());
        if clean.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_run = 0;
            lines.push(clean);
        }
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }

    let body = lines.join("\n");
    match title {
        Some(t) if !body.is_empty() => format!("# {t}\n{body}"),
        Some(t) => format!("# {t}"),
        None => body,
    }
}

fn strip_tag_block(input: &str, open_pat: &str, close_pat: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;

    while let Some(rel_start) = lower[pos..].find(open_pat) {
        let start = pos + rel_start;
        out.push_str(&input[pos..start]);
        if let Some(rel_end) = lower[start + open_pat.len()..].find(close_pat) {
            pos = start + open_pat.len() + rel_end + close_pat.len();
        } else {
            pos = input.len();
            break;
        }
    }
    if pos < input.len() {
        out.push_str(&input[pos..]);
    }
    out
}

fn strip_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for c in input.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out
}

fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        let scan_end = crate::tools::floor_utf8(after, 12);
        if let Some(semi) = after[..scan_end].find(';') {
            let ent = &after[..=semi];
            if let Some(decoded) = decode_single_entity(ent) {
                out.push_str(&decoded);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = &rest[amp + 1..];
    }
    out.push_str(rest);
    out
}

fn decode_single_entity(ent: &str) -> Option<String> {
    match ent {
        "&amp;" => Some("&".to_string()),
        "&lt;" => Some("<".to_string()),
        "&gt;" => Some(">".to_string()),
        "&quot;" => Some("\"".to_string()),
        "&#39;" | "&apos;" => Some("'".to_string()),
        "&nbsp;" => Some(" ".to_string()),
        _ if ent.starts_with("&#x") || ent.starts_with("&#X") => {
            let hex = &ent[3..ent.len() - 1];
            u32::from_str_radix(hex, 16)
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string())
        }
        _ if ent.starts_with("&#") => {
            let dec = &ent[2..ent.len() - 1];
            dec.parse::<u32>()
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string())
        }
        _ => None,
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn cap_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SandboxMode;
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn url_encode_encodes_spaces_and_utf8() {
        assert_eq!(
            url_encode("temperatura Buenos Aires?"),
            "temperatura+Buenos+Aires%3F"
        );
        assert_eq!(url_encode("Córdoba"), "C%C3%B3rdoba");
    }

    #[test]
    fn extract_weather_location_handles_explicit_city_auto_ip_and_non_weather() {
        assert_eq!(
            extract_weather_location("¿Qué temperatura hace ahora en Buenos Aires?").as_deref(),
            Some("Buenos Aires")
        );
        assert_eq!(
            extract_weather_location("qué temperatura hace en tiempo real?").as_deref(),
            Some("")
        );
        assert_eq!(extract_weather_location("rust async traits tutorial"), None);
    }

    #[test]
    fn parse_bing_rss_items_extracts_titles_links_and_decodes_entities() {
        let xml = r#"
        <rss><channel>
          <item>
            <title>Clima &amp; Tiempo en Buenos Aires</title>
            <link>https://example.com/clima</link>
            <description><![CDATA[<p>Temperatura actual: <b>20&deg;C</b> &amp; soleado.</p>]]></description>
          </item>
          <item>
            <title>Pronóstico extendido</title>
            <link>https://example.com/pronostico</link>
            <description>Mañana máxima 24C</description>
          </item>
        </channel></rss>
        "#;

        let items = parse_bing_rss_items(xml, 5);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].title, "Clima & Tiempo en Buenos Aires");
        assert_eq!(items[0].link, "https://example.com/clima");
        assert!(items[0].snippet.contains("20"));
        assert!(items[0].snippet.contains("& soleado."));
        assert_eq!(items[1].title, "Pronóstico extendido");
    }

    #[test]
    fn html_to_compact_text_strips_boilerplate_and_preserves_readable_text() {
        let html = r#"
        <html>
          <head>
            <title>Mi Página &amp; Info</title>
            <style>body { color: red; }</style>
          </head>
          <body>
            <nav>Menu Home About</nav>
            <script>console.log("noise");</script>
            <h1>Título</h1>
            <p>Primer párrafo con <b>texto</b>.</p>
            <!-- comentario oculto -->
            <p>Segundo párrafo &quot;ok&quot;.</p>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        "#;

        let text = html_to_compact_text(html);
        assert!(text.contains("# Mi Página & Info"));
        assert!(text.contains("Título"));
        assert!(text.contains("Primer párrafo con texto."));
        assert!(text.contains("Segundo párrafo \"ok\"."));
        assert!(!text.contains("console.log"));
        assert!(!text.contains("color: red"));
        assert!(!text.contains("Menu Home"));
        assert!(!text.contains("Copyright 2026"));
        assert!(!text.contains("comentario oculto"));
    }

    #[tokio::test]
    async fn web_fetch_reads_mock_http_server_and_truncates() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 2048];
            let _ = sock.read(&mut req_buf).await;
            let body = format!(
                "<html><title>Mock</title><body><p>START_INFO {} END_INFO</p></body></html>",
                "x".repeat(400)
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let mut ctx = ToolContext::test_default(PathBuf::from("."), SandboxMode::ReadOnly);
        ctx.max_output_bytes = 220;

        let out = WebFetchTool
            .execute(json!({"url": format!("http://{addr}/page")}), &ctx)
            .await
            .expect("web_fetch succeeds");
        server.await.unwrap();

        assert!(!out.is_error);
        assert!(out.truncated);
        assert!(out.content.len() <= 220);
        assert!(out.content.contains("# Mock"));
        assert!(out.content.contains("START_INFO"));
        assert!(out.content.contains("END_INFO"));
    }
}
