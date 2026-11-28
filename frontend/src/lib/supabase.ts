/**
 * ChessDNA AI — browser Supabase Auth client.
 *
 * Only the project's publishable (or legacy anon) key is permitted here.
 * Never place a service_role/secret key or a database password in Vite env.
 * The Python backend remains the sole application data API and verifies JWTs.
 */
import { createClient } from '@supabase/supabase-js'

const url = import.meta.env.VITE_SUPABASE_URL?.trim()
const publicKey = (
  import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY ||
  import.meta.env.VITE_SUPABASE_ANON_KEY ||
  ''
).trim()

export const supabaseConfigured = Boolean(url && publicKey)

export const supabase = supabaseConfigured
  ? createClient(url!, publicKey, {
      auth: {
        autoRefreshToken: true,
        persistSession: true,
        detectSessionInUrl: true,
      },
    })
  : null

export const apiBaseUrl = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')
