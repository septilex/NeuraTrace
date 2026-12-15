// Rebuild Digits.html after editing viewer.html, reusing the trained model already inside it.
const fs=require('fs')
const model=fs.readFileSync('Digits.html','utf8').match(/const model=(\{.*\});/)[1]
JSON.parse(model)
fs.writeFileSync('Digits.html',fs.readFileSync('viewer.html','utf8').replace('MODEL_DATA',()=>model))
