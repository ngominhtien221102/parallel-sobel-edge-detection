// Worker pool for the parallel version. Runs both on the page and inside each worker.

// ms, same time base on the page and in workers
function clock() {
  return performance.timeOrigin + performance.now();
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  importScripts("sobel.js");

  self.onmessage = function (e) {
    const msg = e.data;
    if (msg.type === "echo") {
      self.postMessage(msg);
      return;
    }
    if (msg.type === "clock") {
      self.postMessage({ type: "clock", at: clock() });
      return;
    }
    const receivedAt = clock();
    const edge = Sobel.computeStrip(msg.local, msg.W, msg.rows);
    const sentAt = clock();
    self.postMessage({ type: "strip", edge: edge, receivedAt: receivedAt, sentAt: sentAt }, [edge.buffer]);
  };
  self.postMessage({ type: "ready" });
} else {
  const workerUrl = document.currentScript.src;

  function waitReady(worker) {
    return new Promise(function (resolve, reject) {
      worker.onmessage = function () { resolve(); };
      worker.onerror = function () { reject(new Error("Worker failed to start")); };
    });
  }

  // worker clock - page clock, NTP style (keep the sample with the lowest RTT)
  function clockOffset(worker, samples) {
    return new Promise(function (resolve, reject) {
      let best = { rtt: Infinity, offset: 0 };
      let count = 0;
      let sentAt = 0;
      function send() {
        sentAt = clock();
        worker.postMessage({ type: "clock" });
      }
      worker.onmessage = function (e) {
        const receivedAt = clock();
        const rtt = receivedAt - sentAt;
        if (rtt < best.rtt) best = { rtt: rtt, offset: e.data.at - (sentAt + receivedAt) / 2 };
        if (++count < samples) send();
        else resolve(best.offset);
      };
      worker.onerror = function () { reject(new Error("Worker failed")); };
      send();
    });
  }

  function askWorker(worker, offset, local, w, rows) {
    return new Promise(function (resolve, reject) {
      let postedAt = 0;
      worker.onmessage = function (e) {
        const returnedAt = clock();
        resolve({
          edge: e.data.edge,
          postedAt: postedAt,
          receivedAt: e.data.receivedAt - offset,
          sentAt: e.data.sentAt - offset,
          returnedAt: returnedAt
        });
      };
      worker.onerror = function () { reject(new Error("Worker failed")); };
      postedAt = clock();
      worker.postMessage({ type: "strip", local: local, W: w, rows: rows }, [local.buffer]);
    });
  }

  function Pool(partCount) {
    this.partCount = partCount;
    this.workers = [];
    this.offsets = [];
    this.startupMs = 0;
  }

  Pool.create = function (partCount) {
    const pool = new Pool(partCount);
    const startedAt = clock();
    const ready = [];
    for (let p = 0; p < partCount; p++) {
      const worker = new Worker(workerUrl);
      pool.workers.push(worker);
      ready.push(waitReady(worker));
    }
    return Promise.all(ready).then(async function () {
      pool.startupMs = clock() - startedAt;
      for (let p = 0; p < partCount; p++) pool.offsets.push(await clockOffset(pool.workers[p], 100));
      return pool;
    });
  };

  Pool.prototype.run = function (gray, w, h) {
    const startedAt = clock();
    const jobs = [];
    let y0 = 0;
    for (let p = 0; p < this.partCount; p++) {
      const rows = Sobel.rowsOf(h, this.partCount, p);
      if (rows === 0) {
        jobs.push(Promise.resolve({
          edge: new Uint8Array(0),
          postedAt: startedAt, receivedAt: startedAt, sentAt: startedAt, returnedAt: startedAt
        }));
        continue;
      }
      const local = Sobel.buildLocal(gray, w, y0, rows, p === 0, p === this.partCount - 1);
      jobs.push(askWorker(this.workers[p], this.offsets[p], local, w, rows));
      y0 += rows;
    }
    return Promise.all(jobs).then(function (parts) {
      const lastReturnedAt = Math.max.apply(null, parts.map(function (part) { return part.returnedAt; }));
      const edge = new Uint8Array(w * h);
      let offset = 0;
      for (let i = 0; i < parts.length; i++) {
        edge.set(parts[i].edge, offset);
        offset += parts[i].edge.length;
      }
      const finishedAt = clock();
      return {
        edge: edge,
        timing: { startedAt: startedAt, lastReturnedAt: lastReturnedAt, finishedAt: finishedAt, parts: parts }
      };
    });
  };

  // One-way time = total time / (2 * iterations). The payload is copied, not transferred.
  Pool.prototype.pingPong = function (bytes, iterations) {
    const worker = this.workers[0];
    const payload = new Uint8Array(bytes);
    let count = 0;
    let startedAt = 0;
    return new Promise(function (resolve, reject) {
      function send() {
        worker.postMessage({ type: "echo", payload: payload });
      }
      worker.onmessage = function () {
        if (++count < iterations) send();
        else resolve((clock() - startedAt) / (2 * iterations));
      };
      worker.onerror = function () { reject(new Error("Worker failed")); };
      startedAt = clock();
      send();
    });
  };

  Pool.prototype.close = function () {
    const startedAt = clock();
    this.workers.forEach(function (worker) { worker.terminate(); });
    this.workers = [];
    return clock() - startedAt;
  };

  self.ParallelPool = Pool;
}
