import { createReadStream, existsSync, statSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { defineConfig } from 'vite';

/**
 * The demo ships gzip-compressed data that it decodes itself. Vite's static
 * server would answer a request for `x.gz` with `Content-Encoding: gzip`, so the
 * browser would decompress it first and the app's own decoding would fail.
 * Static hosts send the file as it is; do the same here, in dev and preview.
 */
function rawGzip() {
  return {
    name: 'raw-gzip-files',
    configureServer(server: any) {
      server.middlewares.use(serveRaw(server.config.publicDir));
    },
    configurePreviewServer(server: any) {
      server.middlewares.use(serveRaw(resolve(server.config.root, server.config.build.outDir)));
    },
  };
}

function serveRaw(dir: string) {
  const root = resolve(dir);
  return (req: any, res: any, next: () => void) => {
    const pathname = decodeURIComponent(String(req.url || '').split('?')[0]);
    if (!pathname.endsWith('.gz')) return next();
    const file = resolve(root, `.${pathname}`);
    if (!file.startsWith(root + sep) || !existsSync(file)) return next();
    res.setHeader('Content-Type', 'application/gzip');
    res.setHeader('Content-Length', String(statSync(file).size));
    createReadStream(file).pipe(res);
  };
}

export default defineConfig({
  plugins: [rawGzip()],
  // Relative asset URLs: the folder can be served at /, /rover-demo/ or any
  // other sub-path without a rebuild.
  base: './',
  build: {
    outDir: '../web-demo',
    emptyOutDir: true,
    target: 'es2022',
    assetsInlineLimit: 0,
    sourcemap: false,
    cssMinify: true,
    reportCompressedSize: false,
  },
  server: {
    port: 8260,
    strictPort: true,
  },
  preview: {
    port: 8261,
    strictPort: true,
  },
});
