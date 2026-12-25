import { Link } from 'react-router-dom'
import { UserButton, Show, SignInButton } from '@clerk/react'
import { LayoutDashboard, ScanSearch, MoreHorizontal, Pencil, Search, SquarePen, Trash2 } from 'lucide-react'
import { authEnabled } from '@/components/auth'
import { Wordmark } from '@/components/logo'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { Kbd } from '@/components/ui/kbd'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
  useSidebar,
} from '@/components/ui/sidebar'
import { groupByAge, type Conversation } from '@/lib/chat-store'

export function ChatSidebar({
  conversations,
  activeId,
  isAdmin,
  onNew,
  onSearch,
  onRename,
  onDelete,
}: {
  conversations: Conversation[]
  activeId?: string
  isAdmin: boolean
  onNew: () => void
  onSearch: () => void
  onRename: (conversation: Conversation) => void
  onDelete: (conversation: Conversation) => void
}) {
  const { setOpenMobile } = useSidebar()
  const close = () => setOpenMobile(false)

  return (
    <Sidebar>
      <SidebarHeader className="gap-3 p-3">
        <Link to="/" aria-label="Aegis home" className="self-start rounded-md px-1 pt-1 outline-offset-4">
          <Wordmark />
        </Link>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton
              onClick={() => {
                onNew()
                close()
              }}
            >
              <SquarePen /> <span>New chat</span>
            </SidebarMenuButton>
          </SidebarMenuItem>
          <SidebarMenuItem>
            <SidebarMenuButton
              onClick={() => {
                close()
                onSearch()
              }}
            >
              <Search /> <span>Search chats</span>
              <Kbd className="ml-auto">Ctrl K</Kbd>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>

      <SidebarContent>
        {conversations.length === 0 ? (
          <p className="px-5 py-4 text-sm text-muted-foreground">Your chats will appear here. They are kept in this browser.</p>
        ) : (
          groupByAge(conversations).map((group) => (
            <SidebarGroup key={group.label}>
              <SidebarGroupLabel>{group.label}</SidebarGroupLabel>
              <SidebarGroupContent>
                <SidebarMenu>
                  {group.items.map((c) => (
                    <SidebarMenuItem key={c.id}>
                      <SidebarMenuButton asChild isActive={c.id === activeId}>
                        <Link to={`/chat/${c.id}`} onClick={close}>
                          <span className="truncate">{c.title}</span>
                        </Link>
                      </SidebarMenuButton>
                      <DropdownMenu>
                        <DropdownMenuTrigger asChild>
                          <SidebarMenuAction showOnHover aria-label={`Options for ${c.title}`}>
                            <MoreHorizontal />
                          </SidebarMenuAction>
                        </DropdownMenuTrigger>
                        <DropdownMenuContent side="right" align="start">
                          <DropdownMenuItem onSelect={() => onRename(c)}>
                            <Pencil /> Rename
                          </DropdownMenuItem>
                          <DropdownMenuItem variant="destructive" onSelect={() => onDelete(c)}>
                            <Trash2 /> Delete
                          </DropdownMenuItem>
                        </DropdownMenuContent>
                      </DropdownMenu>
                    </SidebarMenuItem>
                  ))}
                </SidebarMenu>
              </SidebarGroupContent>
            </SidebarGroup>
          ))
        )}
      </SidebarContent>

      <SidebarFooter className="border-t p-3">
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton asChild>
              <Link to="/hidden">
                <ScanSearch /> <span>Find hidden data</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
        {isAdmin ? (
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton asChild>
                <Link to="/dashboard/incidents">
                  <LayoutDashboard /> <span>Admin console</span>
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
          </SidebarMenu>
        ) : null}
        {authEnabled ? (
          <div className="flex min-h-9 items-center px-1">
            <Show when="signed-in">
              <UserButton showName />
            </Show>
            <Show when="signed-out">
              <SignInButton mode="modal">
                <Button size="sm" variant="outline">
                  Sign in
                </Button>
              </SignInButton>
            </Show>
          </div>
        ) : (
          <p className="px-2 text-xs text-muted-foreground">Sign-in is off on this install.</p>
        )}
      </SidebarFooter>
    </Sidebar>
  )
}
