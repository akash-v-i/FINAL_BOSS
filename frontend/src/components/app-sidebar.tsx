import { NavLink, Link } from 'react-router-dom'
import {
  AudioWaveform,
  ChartColumn,
  Columns2,
  Download,
  History,
  Network,
  ScanLine,
  ScanText,
  SlidersHorizontal,
  Tags,
  Wifi,
  WifiOff,
  ChartNoAxesColumn,
  ArrowLeft,
  FileText,
  Activity,
  MessageSquareWarning,
  MessageSquare,
  ScanSearch,
} from 'lucide-react'
import type { ComponentType, SVGProps } from 'react'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
} from '@/components/ui/sidebar'
import { Wordmark } from '@/components/logo'
import { MODULE_LIST } from '@/moduleInfo'
import { ledgerCsvUrl } from '@/api/client'
import { useBackendHealth, usePolicy } from '@/api/hooks'

type Icon = ComponentType<SVGProps<SVGSVGElement>>

const MODULE_ICON: Record<string, Icon> = {
  ocr_injection: ScanText,
  metadata: Tags,
  statistical_stego: ChartNoAxesColumn,
  dct_analysis: AudioWaveform,
  cnn_stego: Network,
  pdf_structure: FileText,
  hidden_content: ScanSearch,
}

const GATEWAY: { to: string; label: string; icon: Icon; end?: boolean }[] = [
  { to: '/dashboard', label: 'Scan', icon: ScanLine, end: true },
  { to: '/dashboard/incidents', label: 'Blocked messages', icon: MessageSquareWarning },
  { to: '/dashboard/history', label: 'History', icon: History },
  { to: '/dashboard/demo', label: 'Attack demo', icon: Columns2 },
  { to: '/dashboard/analytics', label: 'Analytics', icon: Activity },
]

const REFERENCE: { to: string; label: string; icon: Icon }[] = [
  { to: '/dashboard/evaluation', label: 'Evaluation', icon: ChartColumn },
  { to: '/dashboard/policy', label: 'Policy', icon: SlidersHorizontal },
]

function NavItem({ to, label, icon: Icon, end }: { to: string; label: string; icon: Icon; end?: boolean }) {
  return (
    <SidebarMenuItem>
      <NavLink to={to} end={end}>
        {({ isActive }) => (
          <SidebarMenuButton asChild isActive={isActive} tooltip={label}>
            <span>
              <Icon />
              <span>{label}</span>
            </span>
          </SidebarMenuButton>
        )}
      </NavLink>
    </SidebarMenuItem>
  )
}

export function AppSidebar() {
  const health = useBackendHealth()
  const { data: policy } = usePolicy()
  const states = new Map(policy?.detectors.map((d) => [d.name, d]))

  return (
    <Sidebar>
      <SidebarHeader className="h-14 justify-center border-b px-4">
        <Link to="/" aria-label="Aegis home" className="rounded-md outline-offset-4">
          <Wordmark />
        </Link>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupLabel>Gateway</SidebarGroupLabel>
          <SidebarGroupContent>
            <SidebarMenu>
              {GATEWAY.map((item) => (
                <NavItem key={item.to} {...item} />
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup>
          <SidebarGroupLabel>Detectors</SidebarGroupLabel>
          <SidebarGroupContent>
            <SidebarMenu>
              {MODULE_LIST.map((module) => {
                const status = states.get(module.id)
                const note = !status ? null : !status.available ? 'Off' : status.advisory ? 'Advisory' : null
                return (
                  <SidebarMenuItem key={module.id}>
                    <NavLink to={`/dashboard/modules/${module.id}`}>
                      {({ isActive }) => {
                        const Icon = MODULE_ICON[module.id]
                        return (
                          <SidebarMenuButton asChild isActive={isActive} tooltip={module.name}>
                            <span>
                              <Icon />
                              <span>{module.short}</span>
                            </span>
                          </SidebarMenuButton>
                        )
                      }}
                    </NavLink>
                    {note ? <SidebarMenuBadge className="top-1.5 text-muted-foreground">{note}</SidebarMenuBadge> : null}
                  </SidebarMenuItem>
                )
              })}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup>
          <SidebarGroupLabel>Reference</SidebarGroupLabel>
          <SidebarGroupContent>
            <SidebarMenu>
              {REFERENCE.map((item) => (
                <NavItem key={item.to} {...item} />
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter className="border-t">
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton asChild>
              <a href={ledgerCsvUrl()} download="aegis-ledger.csv">
                <Download />
                <span>Export ledger (CSV)</span>
              </a>
            </SidebarMenuButton>
          </SidebarMenuItem>
          <SidebarMenuItem>
            <SidebarMenuButton asChild>
              <Link to="/hidden">
                <ScanSearch />
                <span>Find hidden data</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
          <SidebarMenuItem>
            <SidebarMenuButton asChild>
              <Link to="/chat">
                <MessageSquare />
                <span>Open chat</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
          <SidebarMenuItem>
            <SidebarMenuButton asChild>
              <Link to="/">
                <ArrowLeft />
                <span>Back to site</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
        <p
          className="flex items-center gap-2 px-2 pb-1 text-xs text-muted-foreground"
          role="status"
          aria-live="polite"
        >
          {health.isError ? <WifiOff className="size-3.5" aria-hidden /> : <Wifi className="size-3.5" aria-hidden />}
          {health.isError ? 'API not reachable' : health.isPending ? 'Checking API' : 'API connected'}
        </p>
      </SidebarFooter>
    </Sidebar>
  )
}
