const fs = require('node:fs');
const assert = require('node:assert/strict');
const modules='/Volumes/Work/Data Engineer Projects/YANTRIKA/Fintech - Components/financial-platform-context/components/intelligence-command-centre/node_modules/';
const {chromium}=require(modules+'playwright');
const {AxeBuilder}=require(modules+'@axe-core/playwright');
(async()=>{
 const info=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
 const browser=await chromium.launch({headless:true});const results=[];
 try {
 for(const [label,width,height,role] of [['desktop',1440,1000,'admin'],['mobile',390,844,'viewer']]){
  const context=await browser.newContext({viewport:{width,height}});const page=await context.newPage();const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(info.url,{waitUntil:'networkidle'});
  await page.locator('#token-input').fill(info.tokens[role]);await page.locator('#role-hint').selectOption(role);
  await page.locator('#auth-form button[type=submit]').click();
  await page.waitForFunction(()=>document.querySelector('#models-tbody').textContent.includes('browser-fixed'));
  const axe=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa','wcag22aa']).analyze();
  const violations=axe.violations.map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}));
  const wrappers=await page.locator('.table-wrap').evaluateAll(nodes=>nodes.map(n=>({name:n.getAttribute('aria-label'),tabIndex:n.tabIndex,role:n.getAttribute('role')})));
  const reached=new Set();await page.locator('#token-input').focus();
  for(let i=0;i<120 && reached.size<wrappers.length;i++){
   await page.keyboard.press('Tab');
   const name=await page.evaluate(()=>document.activeElement.classList.contains('table-wrap')?document.activeElement.getAttribute('aria-label'):null);
   if(name)reached.add(name);
  }
  const scrolling=await page.evaluate(async()=>{
   const wrap=[...document.querySelectorAll('.table-wrap')].find(n=>n.scrollWidth>n.clientWidth);
   if(!wrap)return null;wrap.scrollLeft=0;wrap.focus();return wrap.getAttribute('aria-label');
  });
  let keyboardScroll=true;
  if(scrolling){await page.keyboard.press('ArrowRight');await page.waitForTimeout(250);keyboardScroll=await page.evaluate(()=>document.activeElement.scrollLeft>0);}
  await page.locator('#exp-source').selectOption('custom');await page.locator('#exp-custom-json').fill('PRIVATE-UPLOADED-DATA');
  await page.locator('#rollback-reason').fill('PRIVATE-ROLLBACK-REASON');
  const telemetryBefore=await page.locator('#tel-requests').innerText();
  await page.locator('#btn-clear-token').click();
  const clean=await page.evaluate(()=>({token:sessionStorage.getItem('sita_bearer_token'),password:document.querySelector('#token-input').value,
    model:document.querySelector('#models-tbody').textContent.includes('browser-fixed'),form:document.querySelector('#paper-model').value,
    dataset:document.querySelector('#exp-custom-json').value,reason:document.querySelector('#rollback-reason').value,audit:document.querySelector('#tel-head-hmac').textContent,
    telemetry:document.querySelector('#tel-requests').textContent,activity:document.querySelector('#console-log-tbody').textContent}));
  // A delayed response must not restore a previous session after disconnect.
  await page.locator('#token-input').fill(info.tokens[role]);await page.locator('#auth-form button[type=submit]').click();
  await page.waitForFunction(()=>document.querySelector('#models-tbody').textContent.includes('browser-fixed'));
  let release;let arrived;const seen=new Promise(r=>arrived=r);const gate=new Promise(r=>release=r);
  await page.route('**/v1/models',async route=>{arrived();await gate;await route.fulfill({json:{models:[{model_id:'PRIVATE-LATE-MODEL',version:1,status:'active'}],active_deployment:{model_id:'PRIVATE-LATE-MODEL',version:1}}}).catch(()=>{});});
  await page.locator('#btn-refresh-all').click();await seen;await page.locator('#btn-clear-token').click();release();
  await page.waitForTimeout(400);
  const lateLeak=(await page.locator('body').innerText()).includes('PRIVATE-LATE-MODEL');
  await page.unroute('**/v1/models');
  await page.locator('#token-input').fill(info.tokens[role]);await page.locator('#auth-form button[type=submit]').click();
  await page.waitForFunction(()=>document.querySelector('#models-tbody').textContent.includes('browser-fixed'));
  const reconnected=true;
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:info.out+'/'+label+'.png',fullPage:true});
  const row={label,role,violations,wrappers,keyboardReachable:[...reached],keyboardScroll,telemetryBefore,clean,lateLeak,reconnected,errors};
  results.push(row);fs.writeFileSync(info.out+'/browser-results.json',JSON.stringify(results,null,2));
  assert.equal(violations.length,0,JSON.stringify(violations));
  assert.equal(reached.size,7);assert.equal(keyboardScroll,true);
  assert.ok(wrappers.every(w=>w.tabIndex===0&&w.role==='region'&&w.name));
  assert.equal(clean.token,null);assert.equal(clean.password,'');assert.equal(clean.model,false);assert.equal(clean.form,'');assert.equal(clean.dataset,'');assert.ok(!clean.reason.includes('PRIVATE')); 
  assert.equal(clean.audit,'—');assert.equal(clean.telemetry,'—');assert.ok(!clean.activity.includes('/v1/'));assert.equal(lateLeak,false);assert.equal(errors.length,0);
  await context.close();
 }
 console.log(JSON.stringify(results.map(r=>({view:r.label,violations:r.violations.length,keyboardRegions:r.keyboardReachable.length,lateLeak:r.lateLeak,reconnected:r.reconnected}))));
 }finally{await browser.close();}
})().catch(e=>{console.error(e.stack);process.exitCode=1});
