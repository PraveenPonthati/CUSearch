import { useState, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Upload, FileText, Trash2, Search as SearchIcon, Loader2, Database, AlertCircle, File, Cpu, Info } from "lucide-react";
import { useListDocuments, useGetDocument, useDeleteDocument, useUploadDocument, useSearchDocuments, getListDocumentsQueryKey, getGetSearchStatsQueryKey } from "@workspace/api-client-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useToast } from "@/hooks/use-toast";

function DocumentDetailsDialog({ id, open, onOpenChange }: { id: number | null, open: boolean, onOpenChange: (open: boolean) => void }) {
  const { data: document, isLoading } = useGetDocument(id || 0, { query: { enabled: !!id } });

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md bg-card/95 backdrop-blur-xl border-border">
        <DialogHeader>
          <DialogTitle className="font-mono flex items-center gap-2">
            <FileText className="w-4 h-4 text-primary" />
            DOCUMENT_METADATA
          </DialogTitle>
        </DialogHeader>
        {isLoading || !document ? (
          <div className="py-10 flex justify-center"><Loader2 className="w-6 h-6 animate-spin text-primary" /></div>
        ) : (
          <div className="space-y-4 font-mono text-sm">
            <div className="grid grid-cols-3 gap-2 border-b border-border/50 pb-2">
              <span className="text-muted-foreground">ID</span>
              <span className="col-span-2 text-right font-bold">{document.id}</span>
            </div>
            <div className="grid grid-cols-3 gap-2 border-b border-border/50 pb-2">
              <span className="text-muted-foreground">FILENAME</span>
              <span className="col-span-2 text-right truncate" title={document.filename}>{document.filename}</span>
            </div>
            <div className="grid grid-cols-3 gap-2 border-b border-border/50 pb-2">
              <span className="text-muted-foreground">TITLE</span>
              <span className="col-span-2 text-right truncate" title={document.title}>{document.title || "N/A"}</span>
            </div>
            <div className="grid grid-cols-3 gap-2 border-b border-border/50 pb-2">
              <span className="text-muted-foreground">PAGES</span>
              <span className="col-span-2 text-right">{document.pageCount}</span>
            </div>
            <div className="grid grid-cols-3 gap-2 border-b border-border/50 pb-2">
              <span className="text-muted-foreground">CHUNKS</span>
              <span className="col-span-2 text-right">{document.chunkCount}</span>
            </div>
            <div className="grid grid-cols-3 gap-2 border-b border-border/50 pb-2">
              <span className="text-muted-foreground">FILE SIZE</span>
              <span className="col-span-2 text-right">{(document.fileSize / 1024).toFixed(2)} KB</span>
            </div>
            <div className="grid grid-cols-3 gap-2 border-b border-border/50 pb-2">
              <span className="text-muted-foreground">STATUS</span>
              <span className="col-span-2 text-right text-primary">{document.status.toUpperCase()}</span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <span className="text-muted-foreground">CREATED</span>
              <span className="col-span-2 text-right">{new Date(document.createdAt).toLocaleString()}</span>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}

export default function Dashboard() {
  const { data: documents, isLoading: isLoadingDocs, isError: isErrorDocs } = useListDocuments();
  const queryClient = useQueryClient();
  const { toast } = useToast();
  
  const uploadMutation = useUploadDocument();
  const deleteMutation = useDeleteDocument();
  const searchMutation = useSearchDocuments();
  
  const fileInputRef = useRef<HTMLInputElement>(null);
  
  const [searchQuery, setSearchQuery] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [selectedDocId, setSelectedDocId] = useState<number | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleUpload(file);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && file.type === "application/pdf") {
      handleUpload(file);
    } else {
      toast({ title: "Invalid file", description: "Only PDF files are supported.", variant: "destructive" });
    }
  };

  const handleUpload = (file: File) => {
    uploadMutation.mutate(
      { data: { file } },
      {
        onSuccess: (res) => {
          toast({ title: "Upload successful", description: `Indexed ${res.chunksIndexed} chunks from ${res.document.filename}` });
          queryClient.invalidateQueries({ queryKey: getListDocumentsQueryKey() });
          queryClient.invalidateQueries({ queryKey: getGetSearchStatsQueryKey() });
        },
        onError: (err) => {
          toast({ title: "Upload failed", description: err.error || "Unknown error", variant: "destructive" });
        }
      }
    );
  };

  const handleDelete = (id: number) => {
    deleteMutation.mutate(
      { id },
      {
        onSuccess: () => {
          toast({ title: "Document deleted" });
          queryClient.invalidateQueries({ queryKey: getListDocumentsQueryKey() });
          queryClient.invalidateQueries({ queryKey: getGetSearchStatsQueryKey() });
        },
        onError: (err) => {
          toast({ title: "Delete failed", description: err.error || "Unknown error", variant: "destructive" });
        }
      }
    );
  };

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    
    searchMutation.mutate({
      data: { query: searchQuery, topK: 10 }
    });
  };

  return (
    <div className="space-y-6 max-w-6xl mx-auto h-full flex flex-col">
      <div className="flex items-center justify-between flex-shrink-0">
        <h1 className="text-3xl font-mono font-bold tracking-tighter">VECTOR_SEARCH_CONSOLE</h1>
        <Badge variant="outline" className="font-mono text-primary border-primary/50 bg-primary/10 px-3 py-1">CUDA ACCELERATED</Badge>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 flex-1 min-h-0">
        
        {/* Upload & Documents Panel */}
        <div className="space-y-6 lg:col-span-1 flex flex-col h-full">
          <Card className="border-border bg-card/40 backdrop-blur-md flex-shrink-0">
            <CardHeader className="pb-3">
              <CardTitle className="text-lg font-mono flex items-center gap-2">
                <Database className="w-4 h-4 text-primary" />
                INDEX_DOCUMENT
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div 
                className={`border-2 border-dashed rounded-lg p-6 text-center transition-colors cursor-pointer
                  ${isDragging ? 'border-primary bg-primary/5' : 'border-border/60 hover:border-primary/50 hover:bg-muted/30'}
                  ${uploadMutation.isPending ? 'opacity-50 pointer-events-none' : ''}`}
                onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                data-testid="dropzone"
              >
                <input 
                  type="file" 
                  ref={fileInputRef} 
                  className="hidden" 
                  accept="application/pdf"
                  onChange={handleFileChange}
                />
                {uploadMutation.isPending ? (
                  <div className="flex flex-col items-center gap-2 text-primary">
                    <Loader2 className="w-8 h-8 animate-spin" />
                    <span className="font-mono text-xs font-bold tracking-widest mt-2">PROCESSING_VECTORS...</span>
                  </div>
                ) : (
                  <div className="flex flex-col items-center gap-2 text-muted-foreground">
                    <Upload className="w-8 h-8 mb-2 opacity-50 text-foreground" />
                    <span className="text-sm font-medium text-foreground">Drop PDF here or click to browse</span>
                    <span className="text-xs opacity-70">Will be chunked & vectorized automatically</span>
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          <Card className="border-border bg-card/40 backdrop-blur-md flex-1 flex flex-col min-h-0">
            <CardHeader className="pb-3 flex-shrink-0">
              <CardTitle className="text-lg font-mono flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <FileText className="w-4 h-4 text-primary" />
                  CORPUS_LIBRARY
                </div>
                {documents && (
                  <Badge variant="secondary" className="font-mono text-xs">{documents.length} DOCS</Badge>
                )}
              </CardTitle>
            </CardHeader>
            <CardContent className="flex-1 overflow-y-auto pr-2 custom-scrollbar">
              {isLoadingDocs ? (
                <div className="space-y-3">
                  {[1,2,3].map(i => <div key={i} className="h-16 rounded-md bg-muted/50 animate-pulse" />)}
                </div>
              ) : isErrorDocs ? (
                <div className="text-destructive text-sm flex items-center justify-center gap-2 h-20 bg-destructive/10 rounded-md border border-destructive/20">
                  <AlertCircle className="w-4 h-4" />
                  Failed to load documents
                </div>
              ) : documents?.length === 0 ? (
                <div className="text-center py-10 text-muted-foreground/50 text-sm font-mono border border-dashed border-border/50 rounded-md">
                  NO_DOCUMENTS_INDEXED
                </div>
              ) : (
                <div className="space-y-3">
                  {documents?.map(doc => (
                    <div key={doc.id} className="group flex items-center justify-between p-3 rounded-md border border-border/50 bg-background/50 hover:border-primary/40 transition-colors cursor-pointer" onClick={() => setSelectedDocId(doc.id)}>
                      <div className="flex items-start gap-3 min-w-0 flex-1">
                        <File className="w-4 h-4 mt-0.5 flex-shrink-0 text-muted-foreground" />
                        <div className="min-w-0 flex-1 pr-2">
                          <p className="text-sm font-medium truncate" title={doc.title || doc.filename}>
                            {doc.title || doc.filename}
                          </p>
                          <div className="flex items-center gap-2 mt-1 text-[10px] text-muted-foreground font-mono">
                            <span className="opacity-80">{doc.chunkCount} CHUNKS</span>
                            <span className="opacity-50">•</span>
                            <span className={`font-bold tracking-wider ${
                              doc.status === 'ready' ? 'text-primary' : 
                              doc.status === 'error' ? 'text-destructive' : 'text-amber-400 animate-pulse'
                            }`}>
                              {doc.status.toUpperCase()}
                            </span>
                          </div>
                        </div>
                      </div>
                      <Button 
                        variant="ghost" 
                        size="icon" 
                        className="opacity-0 group-hover:opacity-100 h-8 w-8 text-muted-foreground hover:text-destructive hover:bg-destructive/10 transition-all flex-shrink-0"
                        onClick={(e) => { e.stopPropagation(); handleDelete(doc.id); }}
                        disabled={deleteMutation.isPending}
                        title="Delete document"
                        data-testid={`btn-delete-${doc.id}`}
                      >
                        <Trash2 className="w-4 h-4" />
                      </Button>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Search Panel */}
        <div className="space-y-6 lg:col-span-2 flex flex-col h-full">
          <Card className="border-border bg-card/40 backdrop-blur-md flex-shrink-0">
            <CardContent className="p-4 sm:p-6">
              <form onSubmit={handleSearch} className="flex flex-col sm:flex-row gap-3">
                <div className="relative flex-1">
                  <SearchIcon className="absolute left-3.5 top-1/2 -translate-y-1/2 w-5 h-5 text-muted-foreground" />
                  <Input 
                    value={searchQuery}
                    onChange={e => setSearchQuery(e.target.value)}
                    placeholder="Enter semantic query..."
                    className="pl-11 h-12 text-base font-mono bg-background/50 border-border/80 focus-visible:ring-primary/50 focus-visible:border-primary placeholder:opacity-40"
                    data-testid="input-search"
                  />
                </div>
                <Button 
                  type="submit" 
                  disabled={searchMutation.isPending || !searchQuery.trim()}
                  className="h-12 px-8 font-mono font-bold tracking-wider sm:w-36 text-primary-foreground bg-primary hover:bg-primary/90"
                  data-testid="btn-search"
                >
                  {searchMutation.isPending ? <Loader2 className="w-5 h-5 animate-spin" /> : "EXECUTE"}
                </Button>
              </form>
            </CardContent>
          </Card>

          <Card className="border-border bg-card/40 backdrop-blur-md flex-1 overflow-hidden flex flex-col">
            <CardHeader className="pb-3 flex flex-row items-center justify-between flex-shrink-0 border-b border-border/40">
              <CardTitle className="text-lg font-mono flex items-center gap-2">
                <Cpu className="w-4 h-4 text-primary" />
                QUERY_RESULTS
              </CardTitle>
              {searchMutation.data && (
                <div className="text-xs font-mono text-right flex items-center gap-4">
                  <div className="flex flex-col items-end">
                    <span className="text-muted-foreground/60 text-[10px]">LATENCY</span>
                    <span className="text-primary font-bold">{searchMutation.data.searchTimeMs}ms</span>
                  </div>
                  <div className="w-px h-6 bg-border/50 hidden sm:block" />
                  <div className="flex flex-col items-end hidden sm:flex">
                    <span className="text-muted-foreground/60 text-[10px]">VECTORS SCANNED</span>
                    <span className="text-foreground">{searchMutation.data.vectorsSearched.toLocaleString()}</span>
                  </div>
                </div>
              )}
            </CardHeader>
            <CardContent className="flex-1 overflow-y-auto p-0 min-h-[400px]">
              {!searchMutation.data && !searchMutation.isPending ? (
                <div className="h-full flex items-center justify-center text-muted-foreground/30 font-mono text-sm tracking-widest p-6">
                  AWAITING_QUERY
                </div>
              ) : searchMutation.isPending ? (
                <div className="p-6 space-y-4">
                  {[1,2,3,4].map(i => (
                    <div key={i} className="p-5 rounded-lg border border-border/30 bg-background/30 space-y-4">
                      <div className="flex justify-between items-center">
                        <div className="h-4 w-48 bg-muted/50 animate-pulse rounded" />
                        <div className="h-4 w-16 bg-muted/50 animate-pulse rounded" />
                      </div>
                      <div className="space-y-2">
                        <div className="h-3 w-full bg-muted/30 animate-pulse rounded" />
                        <div className="h-3 w-5/6 bg-muted/30 animate-pulse rounded" />
                        <div className="h-3 w-4/6 bg-muted/30 animate-pulse rounded" />
                      </div>
                    </div>
                  ))}
                </div>
              ) : searchMutation.data?.results.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-muted-foreground/50 space-y-3 p-6">
                  <SearchIcon className="w-10 h-10 opacity-20" />
                  <span className="font-mono text-sm tracking-widest">NO_MATCHES_FOUND</span>
                </div>
              ) : (
                <div className="p-6 space-y-4">
                  {searchMutation.data?.results.map((result, i) => (
                    <div key={i} className="p-5 rounded-lg border border-border/50 bg-background/60 space-y-3 hover:border-primary/40 transition-colors group">
                      <div className="flex items-start justify-between gap-4">
                        <div className="min-w-0">
                          <h3 className="text-sm font-semibold text-foreground truncate flex items-center gap-2" title={result.documentTitle || result.filename}>
                            <FileText className="w-3.5 h-3.5 text-muted-foreground" />
                            {result.documentTitle || result.filename}
                          </h3>
                          <div className="flex items-center gap-2 mt-1.5 text-[11px] text-muted-foreground font-mono">
                            <span className="bg-muted/50 px-1.5 py-0.5 rounded">PAGE {result.pageNumber}</span>
                            <span className="bg-muted/50 px-1.5 py-0.5 rounded">CHUNK {result.chunkIndex}</span>
                          </div>
                        </div>
                        <div className="flex flex-col items-end gap-1.5 flex-shrink-0">
                          <span className="text-sm font-mono font-bold text-primary">
                            {(result.score * 100).toFixed(2)}%
                          </span>
                          <Progress value={result.score * 100} className="w-20 h-1.5 bg-muted/50" />
                        </div>
                      </div>
                      <p className="text-sm text-foreground/70 leading-relaxed font-sans mt-2 pt-2 border-t border-border/30">
                        {result.chunkText}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
      <DocumentDetailsDialog id={selectedDocId} open={selectedDocId !== null} onOpenChange={(open) => !open && setSelectedDocId(null)} />
    </div>
  );
}
