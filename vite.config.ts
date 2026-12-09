import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  root: 'examples',
  appType: 'mpa', // Multi-page app mode - serve HTML files directly
  build: {
    outDir: '../dist-demo',
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'examples/index.html'),
        demos: resolve(__dirname, 'examples/demos.html'),
        dashboard: resolve(__dirname, 'examples/training-dashboard.html'),
        explorer: resolve(__dirname, 'examples/features-explorer.html'),
      },
    },
  },
  resolve: {
    alias: {
      'browser-gnn': resolve(__dirname, 'src/index.ts'),
    },
  },
});
