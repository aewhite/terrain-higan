async function waitForViewerReady(page, { timeout } = {}) {
  const result = await page.waitForFunction(
    () => {
      const indicator = document.getElementById("render-indicator");
      const state = indicator?.dataset.state;
      return state === "ready" || state === "failed" ? { state, title: indicator.title } : false;
    },
    undefined,
    { timeout },
  );
  const { state, title } = await result.jsonValue();
  await result.dispose();
  if (state === "failed") throw new Error(title);
  return title;
}

module.exports = { waitForViewerReady };
