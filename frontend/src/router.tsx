import { createBrowserRouter } from 'react-router-dom'
import { AppLayout } from './layouts/app-layout'
import HomePage from './pages/home'
import ScanPage from './pages/scan'
import ResultPage from './pages/result'
import HistoryPage from './pages/history'
import DetectorPage from './pages/detector'
import DemoPage from './pages/demo'
import EvaluationPage from './pages/evaluation'
import PolicyPage from './pages/policy'
import AnalyticsPage from './pages/analytics'
import NotFoundPage from './pages/not-found'
import { AuthRoot, RequireAdmin, RequireAuth } from './components/auth'
import ChatPage from './pages/chat'
import HiddenDataPage from './pages/hidden'
import IncidentsPage from './pages/incidents'
import { SignInPage, SignUpPage } from './pages/sign-in'

export const router = createBrowserRouter([
  {
    element: <AuthRoot />,
    children: [
      { path: '/', element: <HomePage /> },
      { path: '/sign-in/*', element: <SignInPage /> },
      { path: '/sign-up/*', element: <SignUpPage /> },
      {
        element: <RequireAuth />,
        children: [
          { path: '/chat/:chatId?', element: <ChatPage /> },
          { path: '/hidden', element: <HiddenDataPage /> },
          {
            path: '/dashboard',
            element: (
              <RequireAdmin>
                <AppLayout />
              </RequireAdmin>
            ),
            handle: { crumb: 'Console' },
            children: [
              { index: true, element: <ScanPage /> },
              { path: 'incidents', element: <IncidentsPage />, handle: { crumb: 'Blocked messages' } },
              { path: 'history', element: <HistoryPage />, handle: { crumb: 'History' } },
              { path: 'results/:jobId', element: <ResultPage />, handle: { crumb: 'Result' } },
              { path: 'modules/:moduleId', element: <DetectorPage />, handle: { crumb: 'Detector' } },
              { path: 'demo', element: <DemoPage />, handle: { crumb: 'Attack demo' } },
              { path: 'evaluation', element: <EvaluationPage />, handle: { crumb: 'Evaluation' } },
              { path: 'policy', element: <PolicyPage />, handle: { crumb: 'Policy' } },
              { path: 'analytics', element: <AnalyticsPage />, handle: { crumb: 'Analytics' } },
              { path: '*', element: <NotFoundPage /> },
            ],
          },
        ],
      },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
])
