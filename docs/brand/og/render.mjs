import { chromium } from '/Users/xunxun/echostream/web/node_modules/playwright/index.mjs';
const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 1200, height: 627 }, deviceScaleFactor: 2 });
await p.goto('file://' + process.argv[2]);
await p.waitForTimeout(400);
await p.screenshot({ path: process.argv[3] });
await b.close();
