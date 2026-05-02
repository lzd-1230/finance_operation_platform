import { defineConfig } from "vite"
import vue from "@vitejs/plugin-vue"

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5000,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
        ws: true
      },
      "/ws": {
        target: "ws://localhost:8000",
        ws: true
      },
      "/ws/api": {
        target: "ws://localhost:8000",
        ws: true,
        changeOrigin: true
      }
    }
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks: undefined
      }
    }
  },
  resolve: {
    alias: {
      "@": "/src"
    }
  },
  cacheDir: 'node_modules/.vite-new', // 使用新的缓存目录
  test: {
    environment: 'happy-dom',
    globals: true
  }
})
