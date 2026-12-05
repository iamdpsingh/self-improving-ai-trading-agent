const fs=require('node:fs');
const {chromium}=require('/Volumes/Work/Data Engineer Projects/YANTRIKA/Fintech - Components/financial-platform-context/components/intelligence-command-centre/node_modules/playwright');
const {AxeBuilder}=require('/Volumes/Work/Data Engineer Projects/YANTRIKA/Fintech - Components/financial-platform-context/components/intelligence-command-centre/node_modules/@axe-core/playwright');
(async()=>{
 const info=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));const results={views:[],externalRequests:[]};
 const browser=await chromium.launch({headless:true});
 try {
 for(const [label,width,height,role] of [['desktop',1440,1000,'admin'],['mobile',390,844,'viewer']]){
  const context=await browser.newContext({viewport:{width,height}});const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(!r.url().startsWith(info.url))results.externalRequests.push(r.url())});
  const response=await page.goto(info.url,{waitUntil:'networkidle'});const headers=response.headers();
  const unauth=await page.request.get(info.url+'/v1/models');
  await page.locator('#token-input').fill(info.tokens[role]);await page.locator('#role-hint').selectOption(role);
  await page.locator('#auth-form button[type=submit]').click();await page.waitForFunction(()=>document.querySelector('#pill-audit').textContent.includes('VALID'));
  await page.waitForFunction(()=>document.querySelector('#models-tbody').textContent.includes('browser-fixed'));
  const xssExecuted=await page.evaluate(()=>window.__auditXSS===1);
  const injectedElements=await page.locator('img[src="audit-xss"]').count();
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  const disabled=await page.locator('#btn-rollback').isDisabled();
  const axe=await new AxeBuilder({page}).withTags(['wcag2a','wcag2aa','wcag21aa','wcag22aa']).analyze();
  const warnings=axe.violations.map(x=>({id:x.id,impact:x.impact,description:x.description,nodes:x.nodes.map(n=>({target:n.target,failureSummary:n.failureSummary}))}));
  await page.screenshot({path:info.out+'/'+label+'.png',fullPage:true});
  const direct=await page.evaluate(async({token})=>{const r=await fetch('/v1/rollback',{method:'POST',headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'},body:JSON.stringify({reason:'browser permission probe'})});return r.status},{token:info.tokens.viewer});
  await page.locator('#btn-clear-token').click();
  const cleared=await page.evaluate(()=>sessionStorage.getItem('sita_bearer_token')===null && document.querySelector('#token-input').value==='');
  const retained=await page.locator('#models-tbody').innerText();
  results.views.push({label,width,height,role,httpStatus:response.status(),unauthModelsHttp:unauth.status(),viewerDirectRollbackHttp:direct,headers,xssExecuted,injectedElements,viewportOverflow:overflow,rollbackButtonDisabled:disabled,axeViolations:warnings,scriptErrors:errors,disconnectClearsCredential:cleared,modelDataStillVisibleAfterDisconnect:retained.includes('browser-fixed')});
  await context.close();
 }
 fs.writeFileSync(info.out+'/browser-results.json',JSON.stringify(results,null,2)+'\n');console.log(JSON.stringify(results));
 }finally {await browser.close();}
})().catch(e=>{console.error(e.stack);process.exitCode=1});
