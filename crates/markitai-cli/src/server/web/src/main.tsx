import { render } from "preact";
import { initToken } from "./api/token.ts";
import { App, loadInitialPage } from "./app.tsx";
import { CrashBoundary } from "./components/crash.tsx";
import { detectLocale, loadLocale } from "./i18n/index.ts";

// Before anything is fetched: take the launch token and clear it from the address bar.
initToken();
// Load the current page and language in parallel. The shell survives either failure.
await Promise.allSettled([loadLocale(detectLocale()), loadInitialPage()]);

const root = document.getElementById("root");
if (root !== null) {
  render(
    <CrashBoundary>
      <App />
    </CrashBoundary>,
    root,
  );
}
