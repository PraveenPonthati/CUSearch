import { spawn } from "child_process";
import path from "path";
import { db, chunksTable, documentsTable } from "@workspace/db";
import { eq, inArray, sql } from "drizzle-orm";
import { logger } from "../logger.js";

export interface SearchResultItem {
  documentId: number;
  documentTitle: string;
  filename: string;
  chunkText: string;
  score: number;
  pageNumber: number;
  chunkIndex: number;
}

export interface VectorStats {
  totalVectors: number;
  indexSizeBytes: number;
  embeddingDimension: number;
  backendType: string;
}

const pythonScriptPath = path.join(
  process.cwd(),
  "python-service",
  "vec_service.py"
);

function runPython(args: string[], input?: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const proc = spawn("python3", [pythonScriptPath, ...args], {
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
    });

    let stdout = "";
    let stderr = "";

    proc.stdout.on("data", (d) => { stdout += d.toString(); });
    proc.stderr.on("data", (d) => { stderr += d.toString(); });

    if (input) {
      proc.stdin.write(input);
      proc.stdin.end();
    }

    proc.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(`Python process failed (${code}): ${stderr}`));
      } else {
        resolve(stdout.trim());
      }
    });

    proc.on("error", reject);
  });
}

class VectorService {
  async indexDocument(
    docId: number,
    filePath: string,
    title: string
  ): Promise<{ pageCount: number; chunksIndexed: number }> {
    logger.info({ docId, filePath }, "Starting document indexing");

    const output = await runPython(["extract", filePath]);
    const parsed = JSON.parse(output) as {
      chunks: Array<{ text: string; page: number }>;
      page_count: number;
    };

    const { chunks, page_count } = parsed;

    if (chunks.length === 0) {
      return { pageCount: page_count, chunksIndexed: 0 };
    }

    const texts = chunks.map((c) => c.text);
    const embedOutput = await runPython(["embed", "--batch"], JSON.stringify(texts));
    const embeddings = JSON.parse(embedOutput) as number[][];

    await db.delete(chunksTable).where(eq(chunksTable.documentId, docId));

    const rows = chunks.map((c, i) => ({
      documentId: docId,
      chunkIndex: i,
      pageNumber: c.page,
      chunkText: c.text,
      embeddingJson: embeddings[i] ?? [],
    }));

    await db.insert(chunksTable).values(rows);

    logger.info({ docId, chunksIndexed: rows.length }, "Document indexed successfully");
    return { pageCount: page_count, chunksIndexed: rows.length };
  }

  async search(
    query: string,
    topK: number,
    documentIds: number[]
  ): Promise<SearchResultItem[]> {
    const embedOutput = await runPython(["embed", "--single"], query);
    const queryEmbedding = JSON.parse(embedOutput) as number[];

    let chunkQuery = db
      .select({
        id: chunksTable.id,
        documentId: chunksTable.documentId,
        chunkIndex: chunksTable.chunkIndex,
        pageNumber: chunksTable.pageNumber,
        chunkText: chunksTable.chunkText,
        embeddingJson: chunksTable.embeddingJson,
        filename: documentsTable.filename,
        title: documentsTable.title,
      })
      .from(chunksTable)
      .innerJoin(documentsTable, eq(chunksTable.documentId, documentsTable.id))
      .$dynamic();

    if (documentIds && documentIds.length > 0) {
      chunkQuery = chunkQuery.where(inArray(chunksTable.documentId, documentIds));
    }

    const allChunks = await chunkQuery;

    if (allChunks.length === 0) {
      return [];
    }

    const input = {
      query_embedding: queryEmbedding,
      chunks: allChunks.map((c) => ({
        embedding: c.embeddingJson as number[],
        meta: {
          documentId: c.documentId,
          documentTitle: c.title,
          filename: c.filename,
          chunkText: c.chunkText,
          pageNumber: c.pageNumber,
          chunkIndex: c.chunkIndex,
        },
      })),
      top_k: topK,
    };

    const resultOutput = await runPython(["search"], JSON.stringify(input));
    const results = JSON.parse(resultOutput) as Array<{
      score: number;
      meta: {
        documentId: number;
        documentTitle: string;
        filename: string;
        chunkText: string;
        pageNumber: number;
        chunkIndex: number;
      };
    }>;

    return results.map((r) => ({
      documentId: r.meta.documentId,
      documentTitle: r.meta.documentTitle,
      filename: r.meta.filename,
      chunkText: r.meta.chunkText,
      score: r.score,
      pageNumber: r.meta.pageNumber,
      chunkIndex: r.meta.chunkIndex,
    }));
  }

  async removeDocument(docId: number): Promise<void> {
    await db.delete(chunksTable).where(eq(chunksTable.documentId, docId));
  }

  async getTotalVectors(): Promise<number> {
    const result = await db
      .select({ count: sql<number>`count(*)::int` })
      .from(chunksTable);
    return Number(result[0]?.count ?? 0);
  }

  async getStats(): Promise<VectorStats> {
    try {
      const output = await runPython(["stats"]);
      return JSON.parse(output) as VectorStats;
    } catch {
      return {
        totalVectors: 0,
        indexSizeBytes: 0,
        embeddingDimension: 384,
        backendType: "CPU (NumPy)",
      };
    }
  }
}

export const vectorService = new VectorService();
