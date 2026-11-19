import { Link } from 'react-router-dom'
import { Compass } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/page-header'

export default function NotFoundPage() {
  return (
    <EmptyState
      icon={<Compass />}
      title="Nothing lives at this address"
      className="py-24"
      action={
        <Button variant="outline" size="sm" asChild>
          <Link to="/dashboard">Go to the scan console</Link>
        </Button>
      }
    >
      The link may be old, or the scan it pointed to was deleted.
    </EmptyState>
  )
}
