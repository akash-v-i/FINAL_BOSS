import { useEffect, type ReactNode } from 'react'
import { Link, Outlet, useNavigate } from 'react-router-dom'
import { ClerkProvider, RedirectToSignIn, Show, SignInButton, UserButton, useAuth } from '@clerk/react'
import { shadcn } from '@clerk/ui/themes'
import { Button } from '@/components/ui/button'
import { setTokenGetter } from '@/api/client'

/**
 * Sign-in is on when a Clerk publishable key is present. Without one the app
 * runs open, exactly as before, so local development and demos need no account.
 * (The backend mirrors this: it only enforces tokens once CLERK_JWKS_URL is set.)
 */
export const PUBLISHABLE_KEY: string | undefined = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY || undefined
export const authEnabled = Boolean(PUBLISHABLE_KEY)

/** Puts the session token on every API request. */
function AuthBridge() {
  const { getToken } = useAuth()
  // Set during render, not in an effect: child queries fire before a parent's
  // effect would run, and their first request must already carry the token.
  setTokenGetter(() => getToken())
  useEffect(() => () => setTokenGetter(null), [])
  return null
}

/** Root route element. Gives the whole route tree Clerk's context. */
export function AuthRoot() {
  const navigate = useNavigate()
  if (!PUBLISHABLE_KEY) return <Outlet />
  return (
    <ClerkProvider
      publishableKey={PUBLISHABLE_KEY}
      afterSignOutUrl="/"
      signInUrl="/sign-in"
      signUpUrl="/sign-up"
      signInFallbackRedirectUrl="/dashboard"
      signUpFallbackRedirectUrl="/dashboard"
      routerPush={(to: string) => navigate(to)}
      routerReplace={(to: string) => navigate(to, { replace: true })}
      appearance={{ theme: shadcn }}
    >
      <AuthBridge />
      <Outlet />
    </ClerkProvider>
  )
}

/** Layout route that lets only signed-in users through to its children. */
export function RequireAuth({ children }: { children?: ReactNode }) {
  if (!authEnabled) return <>{children ?? <Outlet />}</>
  return (
    <>
      <Show when="signed-in">{children ?? <Outlet />}</Show>
      <Show when="signed-out">
        <RedirectToSignIn />
      </Show>
    </>
  )
}

/** Account menu for the app bar. Renders nothing when sign-in is off. */
export function UserMenu() {
  if (!authEnabled) return null
  return (
    <>
      <Show when="signed-in">
        <UserButton />
      </Show>
      <Show when="signed-out">
        <SignInButton mode="modal">
          <Button size="sm" variant="outline">
            Sign in
          </Button>
        </SignInButton>
      </Show>
    </>
  )
}

/** The home page's primary action: console if signed in, sign-in otherwise. */
export function ConsoleLink({ children, size }: { children: ReactNode; size?: 'sm' | 'default' }) {
  return (
    <Button size={size} asChild>
      <Link to="/dashboard">{children}</Link>
    </Button>
  )
}
