package main

import (
	_ "embed"
	"html"
	"strconv"
	"strings"
)

//go:embed status.html
var statusSource string

// statusHead is the fixed <head>...</head> CSS/shell prefix of status.html,
// split once at startup so rendering uses html.EscapeString + strings.Builder
// without linking html/template + text/template into the binary.
var statusHead = func() string {
	const marker = "<body"
	_, rest, ok := strings.Cut(statusSource, "<head>")
	if !ok {
		panic("status.html missing <head>")
	}
	head, _, ok := strings.Cut(rest, marker)
	if !ok {
		panic("status.html missing <body>")
	}
	return "<head>" + head
}()

// page is what the window shows for a phase: the workbench at its own origin
// (URL), or a status document (HTML). Both empty: leave the window as it is.
type page struct {
	URL  string
	HTML string
}

// status is the template's data. Phase and Cause become data-phase and
// data-cause on <body>, which scripts/desktop_web_e2e.py reads; Paint
// data-paint, which the preload reports as the page shows (pages.go).
type status struct {
	Lang    string
	Paint   int
	Phase   string
	Cause   string
	Title   string
	Body    []string
	Tail    string
	Buttons []button
}

type button struct {
	Label string
	// Href is a markitai-web: request (route in window.go).
	Href    string
	Primary bool
}

// offers is what the page shown in phase p may ask of the app: the status
// page's buttons, and Export PDF on the workbench. The window honors a
// request only in a phase whose page offers it: a link in converted content,
// which the workbench's snapshot frame lets reach window.open, then asks for
// what the page in front offers at most.
func offers(p Phase) []request {
	switch p := p.(type) {
	case Ready:
		return []request{reqPrint}
	case Failed:
		switch p.Cause.(type) {
		case Exited, NotReady:
			return []request{reqRetry, reqShowLog}
		}
		return []request{reqRetry}
	case Stopping:
		if p.Mode == WhenDone {
			return []request{reqStopNow}
		}
	}
	return nil
}

// render maps a phase to what the window shows; a status page is the
// window's paint-th.
func render(p Phase, t Texts, paint int) page {
	s := status{Lang: t.HTMLTag, Paint: paint}
	switch p := p.(type) {
	case Ready:
		return page{URL: p.URL()}
	case Stopped:
		return page{}
	case Preparing, Starting:
		s.Phase, s.Title = "starting", t.Starting
	case Stopping:
		s.Phase, s.Title = "stopping", t.StoppingNow
		if p.Mode == WhenDone {
			s.Title, s.Body = t.StoppingTitle, []string{t.StoppingBody}
		}
	case Failed:
		s.Phase, s.Tail = "failed", p.Tail
		switch c := p.Cause.(type) {
		case Exited:
			s.Cause, s.Title = "exited", t.ExitedTitle
			s.Body = []string{t.ExitedBody(c), t.ExitedHint}
		case NotReady:
			s.Cause, s.Title = "not-ready", t.NotReadyTitle
			s.Body = []string{t.NotReadyBody(int(readyTimeout.Seconds()))}
		case NoProgram:
			s.Cause, s.Title, s.Body = "no-program", t.NoProgramTitle, []string{t.NoProgramBody(c.Path)}
		case SpawnFailed:
			s.Cause, s.Title, s.Body = "spawn-failed", t.SpawnTitle, []string{t.SpawnBody(c.Err)}
		}
	}
	for _, r := range offers(p) {
		switch r {
		case reqRetry:
			s.Buttons = append(s.Buttons, button{Label: t.Retry, Href: openRetry, Primary: true})
		case reqShowLog:
			s.Buttons = append(s.Buttons, button{Label: t.ShowLog, Href: openShowLog})
		case reqStopNow:
			s.Buttons = append(s.Buttons, button{Label: t.StopNow, Href: openStopNow})
		}
	}
	var b strings.Builder
	b.Grow(len(statusHead) + 512)
	b.WriteString("<!doctype html>\n<html lang=\"")
	b.WriteString(html.EscapeString(s.Lang))
	b.WriteString("\">\n")
	b.WriteString(statusHead)
	b.WriteString(`<body data-phase="`)
	b.WriteString(html.EscapeString(s.Phase))
	b.WriteString(`" data-cause="`)
	b.WriteString(html.EscapeString(s.Cause))
	b.WriteString(`" data-paint="`)
	b.WriteString(strconv.Itoa(s.Paint))
	b.WriteString("\">\n<main>\n  <div class=\"spinner\"></div>\n  <h1>")
	b.WriteString(html.EscapeString(s.Title))
	b.WriteString("</h1>\n")
	for _, para := range s.Body {
		b.WriteString("  <p>")
		b.WriteString(html.EscapeString(para))
		b.WriteString("</p>\n")
	}
	if s.Tail != "" {
		b.WriteString("  <pre>")
		b.WriteString(html.EscapeString(s.Tail))
		b.WriteString("</pre>\n")
	}
	if len(s.Buttons) > 0 {
		b.WriteString("  <div class=\"actions\">\n")
		for _, btn := range s.Buttons {
			b.WriteString(`    <a href="`)
			b.WriteString(html.EscapeString(btn.Href))
			b.WriteString(`" target="_blank"`)
			if btn.Primary {
				b.WriteString(` class="primary"`)
			}
			b.WriteString(">")
			b.WriteString(html.EscapeString(btn.Label))
			b.WriteString("</a>\n")
		}
		b.WriteString("  </div>\n")
	}
	b.WriteString("</main>\n</body>\n</html>\n")
	return page{HTML: b.String()}
}
