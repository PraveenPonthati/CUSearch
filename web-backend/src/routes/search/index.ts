import { Router, type IRouter } from "express";
import { db, documentsTable, chunksTable } from "@workspace/db";
import { sql } from "drizzle-orm";
import {
  SearchDocumentsBody,
  SearchDocumentsResponse,
  GetSearchStatsResponse,
} from "@workspace/api-zod";
import { vectorService } from "../../lib/vector-service/index.js";

const router: IRouter = Router();

router.post("/search", async (req, res): Promise<void> => {
  const parsed = SearchDocumentsBody.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: parsed.error.message });
    return;
  }

  const { query, topK = 5, documentIds } = parsed.data;

  const start = Date.now();

  const results = await vectorService.search(query, topK ?? 5, documentIds ?? []);

  const searchTimeMs = Date.now() - start;

  res.json(
    SearchDocumentsResponse.parse({
      results,
      query,
      totalResults: results.length,
      searchTimeMs,
      vectorsSearched: await vectorService.getTotalVectors(),
    })
  );
});

router.get("/search/stats", async (_req, res): Promise<void> => {
  const [docCount] = await db
    .select({ count: sql<number>`count(*)::int` })
    .from(documentsTable);

  const [chunkCount] = await db
    .select({ count: sql<number>`count(*)::int` })
    .from(chunksTable);

  const stats = await vectorService.getStats();

  res.json(
    GetSearchStatsResponse.parse({
      totalDocuments: docCount?.count ?? 0,
      totalChunks: chunkCount?.count ?? 0,
      totalVectors: stats.totalVectors,
      indexSizeBytes: stats.indexSizeBytes,
      embeddingDimension: stats.embeddingDimension,
      backendType: stats.backendType,
    })
  );
});

export default router;
