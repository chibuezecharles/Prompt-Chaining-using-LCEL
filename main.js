import dotenv from "dotenv";
import fs from "fs";
import { ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { RunnableSequence } from "@langchain/core/runnables";

dotenv.config();

const project = process.argv[2];

if (!project) {
    console.log("Usage:");
    console.log('node main.js "Client project description"');
    process.exit(1);
}

const model = new ChatOpenAI({
    model: process.env.MODEL_NAME,
    apiKey: process.env.OPENROUTER_API_KEY,
    configuration: {
        baseURL: "https://openrouter.ai/api/v1",
    },
});

function loadPrompt(path) {
    return fs.readFileSync(path, "utf8");
}

const interpretPrompt = ChatPromptTemplate.fromTemplate(
    loadPrompt("./prompts/01-interpret.txt")
);

const categoriesPrompt = ChatPromptTemplate.fromTemplate(
    loadPrompt("./prompts/02-categories.txt")
);

const selectPrompt = ChatPromptTemplate.fromTemplate(
    loadPrompt("./prompts/03-select-category.txt")
);

const missingPrompt = ChatPromptTemplate.fromTemplate(
    loadPrompt("./prompts/04-missing-requirements.txt")
);

const assessmentPrompt = ChatPromptTemplate.fromTemplate(
    loadPrompt("./prompts/05-assessment.txt")
);

const interpretChain = interpretPrompt.pipe(model);

const categoryChain = categoriesPrompt.pipe(model);

const selectChain = selectPrompt.pipe(model);

const missingChain = missingPrompt.pipe(model);

const assessmentChain = assessmentPrompt.pipe(model);

const chain = RunnableSequence.from([
    async (input) => {
        const interpretation = await interpretChain.invoke({
            project: input.project,
        });

        console.log("\n Stage 1 :");
        console.log(interpretation.content);

        return {
            project: input.project,
            interpretation: interpretation.content,
        };
    },

    async (input) => {
        const categories = await categoryChain.invoke({
            interpretation: input.interpretation,
        });

        console.log("\n Stage 2 :");
        console.log(categories.content);

        return {
            ...input,
            categories: categories.content,
        };
    },

    async (input) => {
        const selected = await selectChain.invoke({
            interpretation: input.interpretation,
            categories: input.categories,
        });

        console.log("\n Stage 3 :");
        console.log(selected.content);

        const selectedText = selected.content;

        const match = selectedText.match(/Selected Category:\s*(.+)/);

        const selectedCategory = match
            ? match[1].trim()
            : selectedText.trim();

        return {
            ...input,
            selectedCategory,
        };
    },

    async (input) => {
        const missing = await missingChain.invoke({
            interpretation: input.interpretation,
            selectedCategory: input.selectedCategory,
        });

        console.log("\n Stage 4 :");
        console.log(missing.content);

        return {
            ...input,
            missingRequirements: missing.content,
        };
    },

    async (input) => {
        const assessment = await assessmentChain.invoke({
            interpretation: input.interpretation,
            selectedCategory: input.selectedCategory,
            missingRequirements: input.missingRequirements,
        });

        console.log("\n Stage 5 :");
        console.log(assessment.content);

        return assessment.content;
    },
]);

try {
  await chain.invoke({
    project,
  });
} catch (err) {
  console.error("Prompt chain failed:");
  console.error(err);
  process.exit(1);
}
