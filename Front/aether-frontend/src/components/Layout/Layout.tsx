import { useState } from 'react';
import { Outlet, NavLink, useLocation } from 'react-router-dom';
import { useMissionContext } from '../../context/MissionContext';

const NAV_ITEMS = [
  { to: '/data-ingestion',  label: 'Data Ingestion',   icon: 'upload_file' },
  { to: '/telemetry-output', label: 'Telemetry Output', icon: 'analytics'   },
];

export default function Layout() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const location = useLocation();
  const { selectedFiles, datasetPath, lastRunStatus, latestTelemetryResult, clearSession } = useMissionContext();

  const pageTitle = NAV_ITEMS.find(n => location.pathname.startsWith(n.to))?.label ?? 'Aether OS';

  return (
    <div className="flex h-screen w-screen overflow-hidden" style={{ background: 'linear-gradient(160deg, #020B1F 0%, #071B3A 55%, #0A2342 100%)' }}>

      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-black/60 z-[900] md:hidden backdrop-blur-sm"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* ── Sidebar ─────────────────────────────────── */}
      <aside
        className={`
          fixed md:relative top-0 left-0 h-screen w-[240px]
          glass-sidebar flex flex-col z-[1000]
          transition-transform duration-300 ease-out md:transform-none
          ${sidebarOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}
        `}
      >
        {/* Brand */}
        <div className="px-6 py-7 flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-primary/30 border border-primary/40 flex items-center justify-center">
            <span className="text-primary-container text-sm font-bold">A</span>
          </div>
          <div>
            <h2 className="text-sm font-semibold text-on-surface leading-none">Aether OS</h2>
            <p className="text-xs text-outline mt-0.5">Space Analytics</p>
          </div>
        </div>

        <div className="h-px bg-white/6 mx-6" />

        {/* Navigation */}
        <nav className="flex-grow p-4 flex flex-col gap-1 mt-2">
          {NAV_ITEMS.map(link => (
            <NavLink
              key={link.to}
              to={link.to}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-medium transition-all duration-220 ${
                  isActive
                    ? 'nav-active'
                    : 'text-on-surface-variant hover:text-on-surface hover:bg-white/5'
                }`
              }
            >
              <span className="material-symbols-outlined text-[18px] opacity-80">{link.icon}</span>
              <span>{link.label}</span>
            </NavLink>
          ))}
        </nav>

        {/* Session strip */}
        <div className="px-5 py-5 border-t border-white/7">
          <div className="flex flex-col gap-2 text-xs text-outline mb-4">
            <div className="flex justify-between">
              <span>Files Staged</span>
              <span className="text-on-surface-variant font-medium">
                {selectedFiles.length > 0 ? selectedFiles.length : (datasetPath ? 'Custom' : '0')}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Pipeline</span>
              <span className="text-on-surface-variant font-medium">{lastRunStatus}</span>
            </div>
            <div className="flex justify-between">
              <span>Telemetry</span>
              <span className={`font-medium ${latestTelemetryResult ? 'text-success' : 'text-outline'}`}>
                {latestTelemetryResult ? 'Secured' : 'Empty'}
              </span>
            </div>
          </div>
          <button
            onClick={clearSession}
            className="w-full py-2 px-3 rounded-lg text-xs text-error/70 hover:text-error hover:bg-error/8 transition-colors duration-200 text-left"
          >
            Clear Session
          </button>
        </div>
      </aside>

      {/* ── Main content ─────────────────────────────── */}
      <main className="flex-grow flex flex-col h-full overflow-hidden relative">

        {/* Topbar */}
        <header className="glass-topbar h-14 flex items-center justify-between px-6 shrink-0 z-[500]">
          <div className="flex items-center gap-3">
            <button
              className="md:hidden p-1.5 rounded-lg text-on-surface-variant hover:text-on-surface hover:bg-white/8 transition-colors"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Open menu"
            >
              <span className="material-symbols-outlined text-xl">menu</span>
            </button>
            <h3 className="text-sm font-semibold text-on-surface">{pageTitle}</h3>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="w-1.5 h-1.5 bg-success rounded-full" />
            <span className="text-xs text-on-surface-variant font-medium hidden sm:inline">Live</span>
          </div>
        </header>

        {/* Scrollable content */}
        <div className="flex-grow overflow-y-auto p-5 md:p-8 z-10">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
