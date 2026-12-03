import { Fragment } from 'react'
import { Link, Outlet, useMatches } from 'react-router-dom'
import { SidebarInset, SidebarProvider, SidebarTrigger } from '@/components/ui/sidebar'
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from '@/components/ui/breadcrumb'
import { Separator } from '@/components/ui/separator'
import { AppSidebar } from '@/components/app-sidebar'
import { ThemeToggle } from '@/components/theme-toggle'
import { UserMenu } from '@/components/auth'
import { useBackendHealth } from '@/api/hooks'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { WifiOff } from 'lucide-react'

export interface RouteHandle {
  crumb?: string
}

function Crumbs() {
  const matches = useMatches()
  const crumbs = matches
    .map((m) => ({ id: m.id, path: m.pathname, label: (m.handle as RouteHandle | undefined)?.crumb }))
    .filter((c): c is { id: string; path: string; label: string } => Boolean(c.label))

  return (
    <Breadcrumb>
      <BreadcrumbList>
        {crumbs.map((crumb, index) => (
          <Fragment key={crumb.id}>
            {index > 0 ? <BreadcrumbSeparator /> : null}
            <BreadcrumbItem>
              {index === crumbs.length - 1 ? (
                <BreadcrumbPage>{crumb.label}</BreadcrumbPage>
              ) : (
                <BreadcrumbLink asChild>
                  <Link to={crumb.path}>{crumb.label}</Link>
                </BreadcrumbLink>
              )}
            </BreadcrumbItem>
          </Fragment>
        ))}
      </BreadcrumbList>
    </Breadcrumb>
  )
}

export function AppLayout() {
  const health = useBackendHealth()

  return (
    <SidebarProvider>
      <AppSidebar />
      <SidebarInset>
        <header className="sticky top-0 z-10 flex h-14 shrink-0 items-center gap-2 border-b bg-background px-4">
          <SidebarTrigger aria-label="Toggle navigation" />
          <Separator orientation="vertical" className="mx-1 h-4 data-vertical:self-center" />
          <Crumbs />
          <div className="ml-auto flex items-center gap-2">
            <ThemeToggle />
            <UserMenu />
          </div>
        </header>
        <main id="main" className="mx-auto w-full max-w-[1200px] flex-1 px-4 py-6 md:px-6">
          {health.isError ? (
            <Alert variant="destructive" className="mb-6">
              <WifiOff />
              <AlertTitle>The Aegis API is not reachable</AlertTitle>
              <AlertDescription>
                Start it from the backend folder with{' '}
                <code className="font-mono text-xs">python -m uvicorn app.main:app --port 8000</code>. Pages below will
                stay empty until it answers.
              </AlertDescription>
            </Alert>
          ) : null}
          <Outlet />
        </main>
      </SidebarInset>
    </SidebarProvider>
  )
}
