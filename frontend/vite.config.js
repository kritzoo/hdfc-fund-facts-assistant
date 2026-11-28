import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The Vite dev server runs on the exact origins allowed by the FastAPI CORS
// middleware. Change both places together if you use a different port.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
  },
})
