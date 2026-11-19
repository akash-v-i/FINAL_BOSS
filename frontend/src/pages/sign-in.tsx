import { SignIn, SignUp } from '@clerk/react'
import { Link } from 'react-router-dom'
import { Wordmark } from '@/components/logo'
import { authEnabled } from '@/components/auth'

function Frame({ children }: { children: React.ReactNode }) {
  return (
    <div className="grid min-h-svh place-items-center bg-background px-4 py-10">
      <div className="flex flex-col items-center gap-6">
        <Link to="/" aria-label="Aegis home">
          <Wordmark />
        </Link>
        {authEnabled ? (
          children
        ) : (
          <p className="max-w-sm text-center text-sm text-muted-foreground">
            Sign-in is not configured for this install, so the console is open. Set VITE_CLERK_PUBLISHABLE_KEY to turn it on.
          </p>
        )}
      </div>
    </div>
  )
}

export function SignInPage() {
  return (
    <Frame>
      <SignIn routing="path" path="/sign-in" signUpUrl="/sign-up" />
    </Frame>
  )
}

export function SignUpPage() {
  return (
    <Frame>
      <SignUp routing="path" path="/sign-up" signInUrl="/sign-in" />
    </Frame>
  )
}
