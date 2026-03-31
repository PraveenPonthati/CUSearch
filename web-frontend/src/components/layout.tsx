import { Link, useLocation } from "wouter";
import { Database, Cpu, Search } from "lucide-react";

export function Layout({ children }: { children: React.ReactNode }) {
  const [location] = useLocation();

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-background text-foreground font-sans">
      <aside className="w-full md:w-64 border-r border-border bg-card/50 flex flex-col backdrop-blur-sm">
        <div className="p-4 border-b border-border flex items-center gap-2">
          <Cpu className="text-primary w-6 h-6" />
          <span className="font-mono font-bold tracking-tight">CUDA_VEC_SEARCH</span>
        </div>
        <nav className="flex-1 p-4 space-y-2">
          <Link 
            href="/" 
            className={`flex items-center gap-2 px-3 py-2 rounded-md text-sm font-medium transition-colors ${location === '/' ? 'bg-primary/10 text-primary' : 'hover:bg-accent text-muted-foreground hover:text-foreground'}`}
          >
            <Search className="w-4 h-4" />
            Search & Index
          </Link>
          <Link 
            href="/stats" 
            className={`flex items-center gap-2 px-3 py-2 rounded-md text-sm font-medium transition-colors ${location === '/stats' ? 'bg-primary/10 text-primary' : 'hover:bg-accent text-muted-foreground hover:text-foreground'}`}
          >
            <Database className="w-4 h-4" />
            Cluster Stats
          </Link>
        </nav>
        <div className="p-4 border-t border-border text-xs text-muted-foreground font-mono">
          <div className="flex items-center justify-between">
            <span>STATUS:</span>
            <span className="text-primary">ONLINE</span>
          </div>
          <div className="flex items-center justify-between mt-1">
            <span>BACKEND:</span>
            <span>CUDA GPU</span>
          </div>
        </div>
      </aside>
      <main className="flex-1 p-6 overflow-y-auto">
        {children}
      </main>
    </div>
  );
}
