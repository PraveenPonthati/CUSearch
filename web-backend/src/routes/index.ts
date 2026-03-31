import { Router, type IRouter } from "express";
import healthRouter from "./health.js";
import documentsRouter from "./documents/index.js";
import searchRouter from "./search/index.js";

const router: IRouter = Router();

router.use(healthRouter);
router.use(documentsRouter);
router.use(searchRouter);

export default router;
