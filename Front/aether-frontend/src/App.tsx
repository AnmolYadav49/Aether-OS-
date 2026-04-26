import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import Layout from './components/Layout/Layout';
import DataIngestion from './pages/DataIngestion';
import TelemetryOutput from './pages/TelemetryOutput';
import { MissionProvider } from './context/MissionContext';

function App() {
  return (
    <MissionProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Layout />}>
            {/* Default: redirect root to Data Ingestion */}
            <Route index element={<Navigate to="/data-ingestion" replace />} />
            <Route path="data-ingestion" element={<DataIngestion />} />
            <Route path="telemetry-output" element={<TelemetryOutput />} />
            {/* Catch-all: redirect any unknown path to Data Ingestion */}
            <Route path="*" element={<Navigate to="/data-ingestion" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </MissionProvider>
  );
}

export default App;
