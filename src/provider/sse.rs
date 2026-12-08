/// A single parsed Server-Sent Events (SSE) frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental SSE parser operating over arbitrary byte chunks.
#[derive(Debug, Default)]
pub struct SseParser {
    raw_buf: Vec<u8>,
    current_event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    /// Feeds a chunk of bytes and returns all complete SSE events parsed so far.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.raw_buf.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some(pos) = self.raw_buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.raw_buf.drain(..=pos).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if let Some(ev) = self.process_line(&line) {
                events.push(ev);
            }
        }

        events
    }

    /// Flushes any trailing line or buffered event at EOF.
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut events = Vec::new();
        if !self.raw_buf.is_empty() {
            let mut line_bytes = std::mem::take(&mut self.raw_buf);
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if let Some(ev) = self.process_line(&line) {
                events.push(ev);
            }
        }
        if let Some(ev) = self.flush_event() {
            events.push(ev);
        }
        events
    }

    fn process_line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            return self.flush_event();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, rest)) => (f, rest.strip_prefix(' ').unwrap_or(rest)),
            None => (line, ""),
        };

        match field {
            "event" => {
                self.current_event = Some(value.to_string());
            }
            "data" => {
                self.data_lines.push(value.to_string());
            }
            _ => {}
        }
        None
    }

    fn flush_event(&mut self) -> Option<SseEvent> {
        let event = self.current_event.take();
        if self.data_lines.is_empty() {
            return None;
        }
        let data = std::mem::take(&mut self.data_lines).join("\n");
        Some(SseEvent { event, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_split_chunks_crlf_comments_and_multiline_data() {
        let mut parser = SseParser::default();

        // Split mid-line and across CRLF
        let e1 = parser.feed(b": keepalive\r\nevent: message_");
        assert!(e1.is_empty());

        let e2 = parser.feed(b"start\r\ndata: {\"a\":1}\r\ndata: {\"b\":2}\r\n\r\ndata: hello");
        assert_eq!(
            e2,
            vec![SseEvent {
                event: Some("message_start".into()),
                data: "{\"a\":1}\n{\"b\":2}".into(),
            }]
        );

        let e3 = parser.feed(b" world\n\n");
        assert_eq!(
            e3,
            vec![SseEvent {
                event: None,
                data: "hello world".into(),
            }]
        );

        // Trailing event without final blank line flushed on finish()
        assert!(parser.feed(b"data: [DONE]").is_empty());
        let tail = parser.finish();
        assert_eq!(
            tail,
            vec![SseEvent {
                event: None,
                data: "[DONE]".into(),
            }]
        );
    }
}
