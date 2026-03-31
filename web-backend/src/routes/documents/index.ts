import { Router, type IRouter } from "express";
import multer from "multer";
import path from "path";
import fs from "fs";
import { db, documentsTable, chunksTable } from "@workspace/db";
import { eq } from "drizzle-orm";
import {
  GetDocumentResponse,
  ListDocumentsResponse,
  DeleteDocumentParams,
  GetDocumentParams,
} from "@workspace/api-zod";
import { vectorService } from "../../lib/vector-service/index.js";

const router: IRouter = Router();

const uploadDir = path.join(process.cwd(), "uploads");
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    cb(null, uploadDir);
  },
  filename: (_req, file, cb) => {
    const unique = `${Date.now()}-${Math.round(Math.random() * 1e9)}`;
    cb(null, `${unique}-${file.originalname}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: 50 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (file.mimetype === "application/pdf") {
      cb(null, true);
    } else {
      cb(new Error("Only PDF files are allowed"));
    }
  },
});

router.get("/documents", async (req, res): Promise<void> => {
  const docs = await db
    .select()
    .from(documentsTable)
    .orderBy(documentsTable.createdAt);
  res.json(ListDocumentsResponse.parse(docs));
});

router.get("/documents/:id", async (req, res): Promise<void> => {
  const raw = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
  const params = GetDocumentParams.safeParse({ id: parseInt(raw, 10) });
  if (!params.success) {
    res.status(400).json({ error: params.error.message });
    return;
  }

  const [doc] = await db
    .select()
    .from(documentsTable)
    .where(eq(documentsTable.id, params.data.id));

  if (!doc) {
    res.status(404).json({ error: "Document not found" });
    return;
  }

  res.json(GetDocumentResponse.parse(doc));
});

router.post("/documents/upload", upload.single("file"), async (req, res): Promise<void> => {
  if (!req.file) {
    res.status(400).json({ error: "No file uploaded" });
    return;
  }

  const filename = req.file.originalname;
  const title = filename.replace(/\.pdf$/i, "").replace(/[-_]/g, " ");

  const [doc] = await db
    .insert(documentsTable)
    .values({
      filename,
      title,
      status: "indexing",
      filePath: req.file.path,
      fileSize: req.file.size,
    })
    .returning();

  res.status(201).json({
    document: doc,
    message: "Document uploaded, indexing started",
    chunksIndexed: 0,
  });

  setImmediate(async () => {
    try {
      const result = await vectorService.indexDocument(doc.id, req.file!.path, title);
      await db
        .update(documentsTable)
        .set({
          status: "ready",
          pageCount: result.pageCount,
          chunkCount: result.chunksIndexed,
        })
        .where(eq(documentsTable.id, doc.id));
    } catch (err) {
      req.log?.error({ err, docId: doc.id }, "Failed to index document");
      await db
        .update(documentsTable)
        .set({ status: "error" })
        .where(eq(documentsTable.id, doc.id));
    }
  });
});

router.delete("/documents/:id", async (req, res): Promise<void> => {
  const raw = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
  const params = DeleteDocumentParams.safeParse({ id: parseInt(raw, 10) });
  if (!params.success) {
    res.status(400).json({ error: params.error.message });
    return;
  }

  const [doc] = await db
    .select()
    .from(documentsTable)
    .where(eq(documentsTable.id, params.data.id));

  if (!doc) {
    res.status(404).json({ error: "Document not found" });
    return;
  }

  await db.delete(documentsTable).where(eq(documentsTable.id, params.data.id));

  try {
    if (fs.existsSync(doc.filePath)) {
      fs.unlinkSync(doc.filePath);
    }
    await vectorService.removeDocument(params.data.id);
  } catch (_e) {
    // cleanup is best-effort
  }

  res.sendStatus(204);
});

export default router;
