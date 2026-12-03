import { useUser } from '@clerk/react'
import { authEnabled } from '@/components/auth'

export interface Viewer {
  /** Key under which this person's chat history is kept. */
  id: string
  firstName: string | null
}

const LOCAL: Viewer = { id: 'local', firstName: null }

function useClerkViewer(): Viewer {
  const { user } = useUser()
  return user ? { id: user.id, firstName: user.firstName } : LOCAL
}

function useLocalViewer(): Viewer {
  return LOCAL
}

// Chosen once at load: Clerk's hooks only work inside its provider.
export const useViewer: () => Viewer = authEnabled ? useClerkViewer : useLocalViewer
