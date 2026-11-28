import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// base './' keeps asset URLs relative so the build can be served from GitHub Pages.
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  // Rebuilding into dist/ must not make the dev server reload the page.
  server: { watch: { ignored: ['**/dist/**'] } },
  build: {
    rollupOptions: {
      output: {
        manualChunks: { three: ['three'], react: ['react', 'react-dom'] },
      },
    },
  },
});
