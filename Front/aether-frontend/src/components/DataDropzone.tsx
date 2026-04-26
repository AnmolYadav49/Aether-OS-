import React, { useState, useRef } from 'react';

export interface DroppedFile {
  name: string;
  size: number;
  type: string;
  path?: string; // For webkitRelativePath
}

export interface DataDropzoneProps {
  onFilesSelected: (files: DroppedFile[]) => void;
  onClear: () => void;
  selectedFiles: DroppedFile[];
}

export default function DataDropzone({ onFilesSelected, onClear, selectedFiles }: DataDropzoneProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const allowedExtensions = ['.json', '.csv', '.tif', '.tiff', '.zip'];
  const MAX_FILE_SIZE_MB = 1024; // 1GB warning/soft-limit

  const validateFiles = (files: File[]): DroppedFile[] => {
    let validFiles: DroppedFile[] = [];
    let hasError = false;

    for (const file of files) {
      if (!file.name) continue;
      
      const ext = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
      // Allow folders (no extension or specific handling) or strict extensions
      const hasExt = file.name.includes('.');
      
      const isValidExt = allowedExtensions.includes(ext) || (!hasExt); // allow foldery looking things
      
      if (!isValidExt && hasExt) {
        setError(`Unsupported file type: ${ext}. Accepted: JSON, CSV, TIF, ZIP or Folders.`);
        hasError = true;
        continue;
      }

      if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
        setError(`Warning: ${file.name} exceeds ${MAX_FILE_SIZE_MB}MB.`);
      }

      validFiles.push({
        name: file.name,
        size: file.size,
        type: file.type,
        path: file.webkitRelativePath || file.name,
      });
    }

    if (!hasError && validFiles.length > 0) {
      setError(null);
    }

    return validFiles;
  };

  const handleDragEnter = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const filesArray = Array.from(e.dataTransfer.files);
      const valid = validateFiles(filesArray);
      if (valid.length > 0) {
        onFilesSelected(valid);
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const filesArray = Array.from(e.target.files);
      const valid = validateFiles(filesArray);
      if (valid.length > 0) {
        onFilesSelected(valid);
      }
    }
  };

  const openFileDialog = () => {
    if (fileInputRef.current) {
      fileInputRef.current.click();
    }
  };

  const formatSize = (bytes: number) => {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  return (
    <div className="w-full flex flex-col gap-4">
      {/* Dropzone Area */}
      <div 
        className={`w-full relative rounded-xl border-2 border-dashed transition-all duration-300 flex flex-col items-center justify-center p-8 cursor-pointer overflow-hidden ${
          isDragging 
            ? 'border-primary-container bg-primary-container/10 scale-[1.02] shadow-[0_0_20px_rgba(0,240,255,0.2)]' 
            : error 
              ? 'border-error/50 bg-error/5'
              : selectedFiles.length > 0
                ? 'border-secondary/50 bg-secondary/5'
                : 'border-white/20 bg-black/40 hover:border-primary-container/50 hover:bg-black/60'
        }`}
        onDragEnter={handleDragEnter}
        onDragLeave={handleDragLeave}
        onDragOver={handleDragOver}
        onDrop={handleDrop}
        onClick={openFileDialog}
      >
        <input 
          type="file" 
          ref={fileInputRef} 
          className="hidden" 
          multiple
          onChange={handleFileChange}
          // @ts-ignore - webkitdirectory is non-standard but widely supported for folder drops
          webkitdirectory="true" 
        />
        
        {/* State: Selected */}
        {selectedFiles.length > 0 ? (
          <div className="flex flex-col items-center text-center w-full z-10 pointer-events-none">
            <div className="bg-secondary/20 p-4 rounded-full mb-4 shrink-0">
              <span className="material-symbols-outlined text-4xl text-secondary symbol-fill animate-pulse">folder_zip</span>
            </div>
            <h3 className="text-xl font-bold text-on-surface mb-2">{selectedFiles.length} Object{selectedFiles.length > 1 ? 's' : ''} Mounted</h3>
            <p className="text-sm text-secondary font-mono bg-black/50 px-3 py-1 rounded max-w-full truncate border border-secondary/20">
              {selectedFiles[0].path}
              {selectedFiles.length > 1 && ` (+${selectedFiles.length - 1} more)`}
            </p>
            <p className="text-xs text-on-surface-variant font-bold mt-4 uppercase tracking-widest">
              Total Payload: {formatSize(selectedFiles.reduce((acc, f) => acc + f.size, 0))}
            </p>
          </div>
        ) : (
          /* State: Idle / Dragging */
          <div className="flex flex-col items-center text-center w-full z-10 pointer-events-none">
            <div className={`p-4 rounded-full mb-4 shrink-0 transition-colors ${isDragging ? 'bg-primary-container/20' : 'bg-white/5'}`}>
              <span className={`material-symbols-outlined text-5xl transition-colors ${isDragging ? 'text-primary-container drop-shadow-[0_0_10px_rgba(0,240,255,0.8)]' : 'text-on-surface-variant'}`}>
                  {isDragging ? 'archive' : 'upload_file'}
              </span>
            </div>
            <h3 className={`text-xl font-bold mb-2 transition-colors ${isDragging ? 'text-primary-container' : 'text-on-surface'}`}>
                {isDragging ? 'Mount Data Array...' : 'Drag & Drop Telemetry Data'}
            </h3>
            <p className="text-sm text-on-surface-variant mb-4 font-medium max-w-xs">
              Supports .json, .csv, .tif, .zip or complete Spectral Folders
            </p>
            <span className="text-xs font-bold uppercase tracking-widest text-primary-container bg-primary-container/10 px-4 py-2 rounded-full border border-primary-container/20">
              Browse Local Drives
            </span>
          </div>
        )}
      </div>

      {/* Error & Clear Actions */}
      <div className="flex justify-between items-start min-h-[24px]">
        {error ? (
          <p className="text-xs font-bold text-error flex items-center gap-1 animate-pulse">
            <span className="material-symbols-outlined text-sm">warning</span> {error}
          </p>
        ) : (
          <div></div>
        )}

        {selectedFiles.length > 0 && (
          <button 
            type="button" 
            onClick={(e) => { e.stopPropagation(); setError(null); onClear(); }}
            className="text-xs font-bold uppercase tracking-widest text-error hover:text-white transition-colors flex items-center gap-1"
          >
            <span className="material-symbols-outlined text-sm">delete</span> Clear Payload
          </button>
        )}
      </div>
    </div>
  );
}
