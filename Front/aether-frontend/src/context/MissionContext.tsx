import { createContext, useContext, useState } from 'react';
import type { ReactNode } from 'react';
import type { DroppedFile } from '../components/DataDropzone';
import type { DownlinkPacket } from '../services/api';

interface MissionContextType {
  // Upload Data States
  selectedFiles: DroppedFile[];
  setSelectedFiles: (files: DroppedFile[]) => void;
  datasetPath: string;
  setDatasetPath: (path: string) => void;
  modelPath: string;
  setModelPath: (path: string) => void;
  scalerPath: string;
  setScalerPath: (path: string) => void;
  experimentalMode: boolean;
  setExperimentalMode: (val: boolean) => void;
  adaptiveMode: boolean;
  setAdaptiveMode: (val: boolean) => void;

  // Pipeline Status States
  lastRunStatus: string;
  setLastRunStatus: (status: string) => void;
  latestTelemetryResult: DownlinkPacket | null;
  setLatestTelemetryResult: (result: DownlinkPacket | null) => void;

  // Global Actions
  clearSession: () => void;
}

const MissionContext = createContext<MissionContextType | undefined>(undefined);

export function MissionProvider({ children }: { children: ReactNode }) {
  const [selectedFiles, setSelectedFiles] = useState<DroppedFile[]>([]);
  const [datasetPath, setDatasetPath] = useState('');
  const [modelPath, setModelPath] = useState('');
  const [scalerPath, setScalerPath] = useState('');
  const [experimentalMode, setExperimentalMode] = useState(true);
  const [adaptiveMode, setAdaptiveMode] = useState(true);

  const [lastRunStatus, setLastRunStatus] = useState<string>('Standby');
  const [latestTelemetryResult, setLatestTelemetryResult] = useState<DownlinkPacket | null>(null);

  const clearSession = () => {
    setSelectedFiles([]);
    setDatasetPath('');
    setModelPath('');
    setScalerPath('');
    setExperimentalMode(true);
    setAdaptiveMode(true);
    setLastRunStatus('Standby (Session Cleared)');
    setLatestTelemetryResult(null);
  };

  return (
    <MissionContext.Provider value={{
      selectedFiles, setSelectedFiles,
      datasetPath, setDatasetPath,
      modelPath, setModelPath,
      scalerPath, setScalerPath,
      experimentalMode, setExperimentalMode,
      adaptiveMode, setAdaptiveMode,
      lastRunStatus, setLastRunStatus,
      latestTelemetryResult, setLatestTelemetryResult,
      clearSession
    }}>
      {children}
    </MissionContext.Provider>
  );
}

export function useMissionContext() {
  const context = useContext(MissionContext);
  if (context === undefined) {
    throw new Error('useMissionContext must be used within a MissionProvider');
  }
  return context;
}
