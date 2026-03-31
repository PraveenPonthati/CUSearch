import { useGetSearchStats } from "@workspace/api-client-react";
import { Card, CardHeader, CardContent } from "@/components/ui/card";
import { Activity, Database, Layers, Hash, HardDrive, Cpu, AlertCircle } from "lucide-react";

function formatBytes(bytes: number) {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

export default function Stats() {
  const { data: stats, isLoading, isError } = useGetSearchStats();

  if (isLoading) {
    return (
      <div className="space-y-8 max-w-5xl mx-auto p-2">
        <div className="flex items-center gap-3 border-b border-border/50 pb-4">
          <Activity className="w-8 h-8 text-primary" />
          <h1 className="text-3xl font-mono font-bold tracking-tighter">SYSTEM_TELEMETRY</h1>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
          {[1,2,3,4,5,6].map(i => (
            <Card key={i} className="border-border/50 bg-card/40 h-32 animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  if (isError || !stats) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] text-destructive space-y-4">
        <AlertCircle className="w-12 h-12 opacity-80" />
        <h2 className="text-xl font-mono font-bold tracking-widest">TELEMETRY_FAILURE</h2>
        <p className="text-sm font-mono opacity-60">Unable to retrieve system statistics.</p>
      </div>
    );
  }

  const metrics = [
    { label: "TOTAL DOCUMENTS", value: stats.totalDocuments.toLocaleString(), icon: Database, color: "text-blue-400", border: "border-blue-500/20" },
    { label: "INDEXED CHUNKS", value: stats.totalChunks.toLocaleString(), icon: Layers, color: "text-indigo-400", border: "border-indigo-500/20" },
    { label: "VECTOR EMBEDDINGS", value: stats.totalVectors.toLocaleString(), icon: Activity, color: "text-primary", border: "border-primary/30" },
    { label: "EMBEDDING DIMS", value: stats.embeddingDimension, icon: Hash, color: "text-purple-400", border: "border-purple-500/20" },
    { label: "INDEX SIZE", value: formatBytes(stats.indexSizeBytes), icon: HardDrive, color: "text-emerald-400", border: "border-emerald-500/20" },
    { label: "COMPUTE BACKEND", value: stats.backendType.toUpperCase(), icon: Cpu, color: "text-amber-400", border: "border-amber-500/20" },
  ];

  return (
    <div className="space-y-8 max-w-5xl mx-auto p-2">
      <div className="flex items-center gap-3 border-b border-border/50 pb-4">
        <Activity className="w-8 h-8 text-primary" />
        <h1 className="text-3xl font-mono font-bold tracking-tighter">SYSTEM_TELEMETRY</h1>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
        {metrics.map((metric, i) => {
          const Icon = metric.icon;
          return (
            <Card key={i} className={`border ${metric.border} bg-card/20 backdrop-blur-md overflow-hidden relative group hover:bg-card/40 transition-colors`}>
              <div className="absolute inset-0 bg-gradient-to-br from-white/5 to-transparent opacity-0 group-hover:opacity-10 transition-opacity duration-500" />
              <CardContent className="p-6 relative z-10 flex flex-col h-full justify-between">
                <div className="flex items-center justify-between mb-6">
                  <span className="text-xs font-mono text-muted-foreground font-bold tracking-widest">{metric.label}</span>
                  <Icon className={`w-5 h-5 ${metric.color} opacity-80 drop-shadow-sm`} />
                </div>
                <div className="text-3xl sm:text-4xl font-mono font-bold text-foreground">
                  {metric.value}
                </div>
              </CardContent>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
