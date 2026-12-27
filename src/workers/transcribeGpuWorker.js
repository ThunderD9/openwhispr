const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

const SAMPLE_RATE = 16000;

function findNodeModulesPackageDir(pkgName) {
  const parts = pkgName.split("/");
  const baseFromFile = __dirname.replace(
    `${path.sep}app.asar${path.sep}`,
    `${path.sep}app.asar.unpacked${path.sep}`
  );
  let dir = baseFromFile;
  for (let i = 0; i < 6; i++) {
    const candidate = path.join(dir, "node_modules", ...parts);
    if (fs.existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return null;
}

function resolveTranscribeCppEntry() {
  const pkgDir = findNodeModulesPackageDir("transcribe-cpp");
  if (!pkgDir) {
    throw new Error("Could not locate transcribe-cpp package directory");
  }
  const entry = path.join(pkgDir, "dist", "index.js");
  return { entryUrl: pathToFileURL(entry).href, baseDir: pkgDir };
}

function resolveWindowsVulkanDll() {
  if (process.platform !== "win32") return null;
  const pkgDir = findNodeModulesPackageDir(
    `@transcribe-cpp/${process.platform}-${process.arch}-cpu-vulkan`
  );
  if (!pkgDir) return null;
  const dll = path.join(pkgDir, "transcribe.dll");
  return fs.existsSync(dll) ? dll : null;
}

function pickLanguage(requested, supportedLanguages) {
  if (!requested || requested === "auto") return undefined;
  const normalized = String(requested).trim().toLowerCase();
  if (!normalized || normalized === "auto") return undefined;
  if (!Array.isArray(supportedLanguages) || supportedLanguages.length === 0) {
    return normalized.split("-")[0];
  }
  if (supportedLanguages.includes(normalized)) return normalized;
  const base = normalized.split("-")[0];
  if (supportedLanguages.includes(base)) return base;
  return undefined;
}

function makeQuietNoise(seconds) {
  let seed = 1;
  const pcm = new Float32Array(seconds * SAMPLE_RATE);
  for (let i = 0; i < pcm.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    pcm[i] = ((seed >>> 16) / 65536) * 0.002 - 0.001;
  }
  return pcm;
}

function createTranscribeGpuRunner() {
  let tcpp = null;
  let model = null;
  let session = null;
  let loadedPath = null;
  let loadedDevice = null;
  let supportedLanguages = [];

  async function ensureModule() {
    if (tcpp) return tcpp;
    // Skip conflicting system/game implicit Vulkan layers (OBS, RTSS, Rockstar, AMD switchable)
    // strictly inside this child worker process so GPU enumeration cannot stall.
    if (process.platform === "win32" && !process.env.VK_LOADER_LAYERS_DISABLE) {
      process.env.VK_LOADER_LAYERS_DISABLE = "~implicit~";
    }
    if (!process.env.TRANSCRIBE_LIBRARY) {
      const dll = resolveWindowsVulkanDll();
      if (dll) process.env.TRANSCRIBE_LIBRARY = dll;
    }
    const { entryUrl } = resolveTranscribeCppEntry();
    tcpp = await import(entryUrl);
    if (typeof tcpp.setLogHandler === "function") {
      tcpp.setLogHandler((level, msg) => {
        if (level <= 2 && msg) {
          process.stderr.write(`[transcribe-cpp:${level}] ${String(msg).trim()}\n`);
        }
      });
    }
    return tcpp;
  }

  function unload() {
    try {
      session?.dispose?.();
    } catch {}
    session = null;
    try {
      model?.dispose?.();
    } catch {}
    model = null;
    loadedPath = null;
    loadedDevice = null;
    supportedLanguages = [];
    return { ok: true };
  }

  async function load({ modelPath }) {
    if (!modelPath || !fs.existsSync(modelPath)) {
      throw new Error(`GGUF model file not found: ${modelPath}`);
    }
    if (model && session && loadedPath === modelPath) {
      return {
        ok: true,
        backend: model.backend,
        device: loadedDevice,
      };
    }
    unload();

    const mod = await ensureModule();
    const backends = await mod.getAvailableBackendsAsync();
    const vulkanDevices = backends.filter((b) => b.kind === "vulkan");
    const chosen =
      vulkanDevices.find((b) => b.deviceType === "gpu") || vulkanDevices[0] || null;
    if (!chosen) {
      throw new Error("No Vulkan GPU device available");
    }

    const loaded = await mod.TranscribeModel.load(modelPath, {
      backend: "vulkan",
      device: chosen,
    });
    const activeBackend = String(loaded.backend || "");
    if (!activeBackend.toLowerCase().startsWith("vulkan")) {
      loaded.dispose?.();
      throw new Error(`Expected Vulkan backend, got "${activeBackend || "unknown"}"`);
    }

    const createdSession = loaded.createSession();
    // Warm up common dictation lengths so Vulkan pipelines compile during startup
    // instead of stalling the user's first dictation.
    for (const seconds of [2, 5]) {
      await createdSession.run(makeQuietNoise(seconds), { timestamps: "none" });
    }

    model = loaded;
    session = createdSession;
    loadedPath = modelPath;
    loadedDevice = chosen.description || chosen.name;
    supportedLanguages = Array.isArray(loaded.capabilities?.languages)
      ? loaded.capabilities.languages.map((l) => String(l).toLowerCase())
      : [];

    return {
      ok: true,
      backend: activeBackend,
      device: loadedDevice,
      arch: loaded.arch,
      variant: loaded.variant,
    };
  }

  async function transcribe({ samplesBuffer, language, includeTimings = false }) {
    if (!model || !session) {
      throw new Error("Vulkan GGUF worker model is not loaded");
    }
    const pcm =
      samplesBuffer instanceof Float32Array
        ? samplesBuffer
        : new Float32Array(
            samplesBuffer.buffer ?? samplesBuffer,
            samplesBuffer.byteOffset ?? 0,
            Math.floor((samplesBuffer.byteLength ?? 0) / 4)
          );
    if (pcm.length === 0) return { text: "" };

    const opts = { timestamps: includeTimings ? "auto" : "none" };
    const lang = pickLanguage(language, supportedLanguages);
    if (lang) opts.language = lang;

    const result = await session.run(pcm, opts);
    return {
      text: (result?.text || "").trim(),
      language: result?.language || undefined,
      timings: result?.timings || undefined,
    };
  }

  return {
    isLoaded: () => Boolean(model && session),
    load,
    transcribe,
    unload,
  };
}

function startWorker() {
  const runner = createTranscribeGpuRunner();
  let port = null;
  let queue = Promise.resolve();

  const handlers = {
    ping: () => ({ ok: true, loaded: runner.isLoaded() }),
    load: (payload) => runner.load(payload),
    transcribe: (payload) => runner.transcribe(payload),
    unload: () => runner.unload(),
    shutdown: async () => {
      runner.unload();
      setImmediate(() => process.exit(0));
      return { ok: true };
    },
  };

  async function dispatch({ id, method, payload }) {
    const handler = handlers[method];
    if (!handler) {
      port.postMessage({ id, error: { message: `unknown method: ${method}` } });
      return;
    }
    try {
      const result = await handler(payload || {});
      port.postMessage({ id, result });
    } catch (error) {
      port.postMessage({ id, error: { message: error?.message || String(error) } });
    }
  }

  process.parentPort.once("message", (event) => {
    port = event.ports[0];
    port.on("message", (msgEvent) => {
      const message = msgEvent.data;
      if (message.method === "ping") {
        dispatch(message);
        return;
      }
      queue = queue.then(() => dispatch(message));
    });
    port.start();
  });
}

if (process.parentPort) {
  startWorker();
}

module.exports = { createTranscribeGpuRunner };
