import { useMissionContext } from '../context/MissionContext';

export default function ReadinessPanel() {
  const { selectedFiles, datasetPath, modelPath, scalerPath } = useMissionContext();

  const totalSize = selectedFiles.length > 0
    ? Number((selectedFiles.reduce((acc, f) => acc + f.size, 0) / (1024 * 1024)).toFixed(2))
    : 0;

  return (
    <div className="flex flex-col items-center justify-center p-8 min-h-[60vh] w-full">
      <div className="glass-panel p-10 max-w-md w-full text-center">
        <span className="material-symbols-outlined text-5xl text-outline/50 mb-5 block">hourglass_empty</span>
        <h2 className="text-lg font-semibold text-on-surface mb-2">Telemetry Unsynced</h2>
        <p className="text-on-surface-variant text-sm mb-8">
          Awaiting pipeline execution. Go to Data Ingestion to launch the analytics pipeline.
        </p>

        <div className="grid grid-cols-2 gap-3 text-left">
          {[
            { label: 'Mounted Size', value: totalSize > 0 ? `${totalSize} MB` : '0 MB', hl: totalSize > 0 },
            { label: 'File Count',   value: selectedFiles.length > 0 ? `${selectedFiles.length}` : '0', hl: selectedFiles.length > 0 },
            { label: 'Dataset Path', value: datasetPath || 'Not set', hl: !!datasetPath },
            { label: 'Model / Scaler', value: (modelPath || scalerPath) ? 'Custom overrides' : 'Defaults', hl: !!(modelPath || scalerPath) },
          ].map(row => (
            <div key={row.label} className="bg-white/4 rounded-xl p-4">
              <p className="label-muted mb-1">{row.label}</p>
              <p className={`text-sm font-semibold truncate ${row.hl ? 'text-primary-container' : 'text-outline'}`}>{row.value}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
