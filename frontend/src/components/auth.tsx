import { useEffect, type ReactNode } from 'react'
import { Link, Outlet, useNavigate } from 'react-router-dom'
import { ClerkProvider, RedirectToSignIn, Show, SignInButton, UserButton, useAuth } from '@clerk/react'
import { shadcn } from '@clerk/ui/themes'
import { Button } from '@/components/ui/button'
import { setTokenGetter } from '@/api/client'
import { useMe } from '@/api/hooks'
import { CopyButton } from '@/components/copy-button'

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
      signInFallbackRedirectUrl="/chat"
      signUpFallbackRedirectUrl="/chat"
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

/**
 * Lets only administrators into the console. The server enforces this on every
 * request; this guard only explains the refusal instead of showing empty pages.
 */
export function RequireAdmin({ children }: { children: ReactNode }) {
  const { data: me, isPending } = useMe(authEnabled)
  if (!authEnabled) return <>{children}</>
  if (isPending) {
    return (
      <div className="grid min-h-svh place-items-center text-sm text-muted-foreground" role="status">
        Checking your access.
      </div>
    )
  }
  // If the check itself failed, the console layout reports the unreachable API.
  if (!me || me.is_admin) return <>{children}</>
  return (
    <main className="grid min-h-svh place-items-center bg-background px-4">
      <div className="w-full max-w-md space-y-4 rounded-xl border bg-card p-6">
        <h1 className="text-lg font-semibold tracking-tight">The console is for administrators</h1>
        <p className="text-sm text-muted-foreground">
          Your account can use the chat. To open the console, add your user ID to APP_ADMIN_USER_IDS on the server and
          restart it.
        </p>
        <p className="flex items-center justify-between gap-2 rounded-md border bg-muted px-3 py-2 font-mono text-xs break-all">
          {me.user_id}
          {me.user_id ? <CopyButton value={me.user_id} label="user ID" /> : null}
        </p>
        <div className="flex items-center gap-3">
          <Button asChild>
            <Link to="/chat">Back to chat</Link>
          </Button>
          <UserMenu />
        </div>
      </div>
    </main>
  )
}
